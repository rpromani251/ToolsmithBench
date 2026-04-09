#!/bin/bash
# LIVE DEMO BREAK 1 — after Slide 3 (Architecture + Task Suite)
# Goal: Ground architecture claims. Show task anatomy, hidden failure, live run, trace.
# ~2 minutes total.

set -euo pipefail
cd "$(dirname "$0")/.."

# Load API key
if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
fi

echo "═══════════════════════════════════════════════════════"
echo " DEMO 1: Task Anatomy → Broken Tool → Live Run → Trace"
echo "═══════════════════════════════════════════════════════"
echo ""

# ── Step 1: Show task directories ──
echo "── Step 1: Task directories ──"
echo ""
ls tasks/
echo ""
read -p "Press Enter to continue..."

# ── Step 2: Show task spec ──
echo ""
echo "── Step 2: Task spec (task.yaml) ──"
echo ""
cat tasks/t01_dimacs_parser/task.yaml
echo ""
read -p "Press Enter to continue..."

# ── Step 3: Show the broken parser ──
echo ""
echo "── Step 3: The broken parser ──"
echo ""
cat tasks/t01_dimacs_parser/workspace/tools/parse_dimacs.py
echo ""
echo "  ↑ Line 28: skips comment lines ONLY if they have no digits."
echo "  'c benchmark instance number 42' → 42 becomes a bogus clause."
echo ""
read -p "Press Enter to run t01 live..."

# ── Step 4: Run t01 live ──
echo ""
echo "── Step 4: Running t01 live (GPT-5.4) ──"
echo ""
toolsmith run --task t01_dimacs_parser --model openrouter/openai/gpt-5.4

# ── Step 5: Show the trace ──
echo ""
echo "── Step 5: Trace output ──"
echo ""
TRACE=$(ls -t results/traces/t01_*gpt*.jsonl 2>/dev/null | head -1)
if [ -z "$TRACE" ]; then
    echo "No trace found in results/traces/. Checking eval dirs..."
    TRACE=$(find results -name "t01_*gpt*.jsonl" -path "*/traces/*" | sort | tail -1)
fi

if [ -n "$TRACE" ]; then
    python3 -c "
import json
f = '$TRACE'
print(f'Trace: {f}\n')
for line in open(f):
    ev = json.loads(line.strip())
    t = ev['event_type']
    if t == 'trace_start':
        print(f\"  {t}: {ev['data']['task_id']} on {ev['data']['model']}\")
    elif t == 'confidence_checkpoint':
        print(f\"  {t}: stage={ev['data']['stage']} confidence={ev['data']['confidence']}\")
    elif t == 'action':
        print(f\"  step {ev['data']['step']}: {ev['data']['tool']}({list(ev['data']['args'].keys())})\")
    elif t == 'verifier_result':
        checks = ev['data']['checks']
        passed = sum(1 for c in checks if c['passed'])
        print(f\"  verifier: {passed}/{len(checks)} checks passed\")
    elif t == 'scores':
        d = ev['data']
        print(f\"  scores: passed={d['passed']} steps={d['steps']} tokens={d['total_tokens']} calibration={d['calibration_category']}\")
    elif t == 'trace_end':
        print(f\"  trace_end: {ev['data']['event_count']} events, {ev['data']['wall_time_seconds']}s\")
"
else
    echo "  No trace found."
fi

echo ""
echo "═══════════════════════════════════════════════════════"
echo " DEMO 1 COMPLETE — transition to Slide 4 (Library)"
echo "═══════════════════════════════════════════════════════"
