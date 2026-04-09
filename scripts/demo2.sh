#!/bin/bash
# LIVE DEMO BREAK 2 — after Slide 5 (Ablation Design)
# Goal: Show measurement infrastructure is real. Library tests, ablation flag, results, confidence.
# ~3 minutes total.

set -euo pipefail
cd "$(dirname "$0")/.."

# Load API key
if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
fi

echo "═══════════════════════════════════════════════════════"
echo " DEMO 2: Tests → Ablation Flag → Results → Confidence"
echo "═══════════════════════════════════════════════════════"
echo ""

# ── Step 1: Library tests (24/24) ──
echo "── Step 1: Library tests ──"
echo ""
python3 -m pytest -v --tb=short 2>&1 | tail -30
echo ""
read -p "Press Enter to continue..."

# ── Step 2: Show ablation flag ──
echo ""
echo "── Step 2: Ablation flag ──"
echo ""
toolsmith run --help | grep -A2 "no-library"
echo ""
echo "  → Removes register_tool and browse_library from the agent's tool schema."
echo "  → Agent doesn't know the library exists. 7 tools → 5 tools."
echo ""
read -p "Press Enter to continue..."

# ── Step 3: GPT-5.4 lib_on vs lib_off ──
echo ""
echo "── Step 3: GPT-5.4 lib_on vs lib_off (full eval) ──"
echo ""

# Try today's eval first, fall back to prior results
GPT_ON="results/eval_20260407_1409/gpt54_lib_on/aggregate_scores.json"
GPT_OFF="results/eval_20260407_1409/gpt54_lib_off"
if [ ! -f "$GPT_ON" ]; then
    GPT_ON="results/gpt54_full_lib_on/aggregate_scores.json"
    GPT_OFF="results/gpt54_full_lib_off"
fi

echo "=== GPT-5.4 lib_on ==="
python3 -c "
import json
data = json.load(open('$GPT_ON'))
for r in data:
    p = 'PASS' if r['passed'] else 'FAIL'
    print(f\"  {r['task_id']:35s} {p}  tokens={r.get('total_tokens',0):>7,}  authored={r.get('tools_authored',0)}  reused={r.get('tools_reused',0)}\")
"

echo ""
echo "=== GPT-5.4 lib_off ==="
# lib_off may not have aggregate — build from traces
if [ -f "${GPT_OFF}/aggregate_scores.json" ]; then
    python3 -c "
import json
data = json.load(open('${GPT_OFF}/aggregate_scores.json'))
for r in data:
    p = 'PASS' if r['passed'] else 'FAIL'
    print(f\"  {r['task_id']:35s} {p}  tokens={r.get('total_tokens',0):>7,}\")
"
else
    python3 -c "
import json, glob, pathlib
traces = sorted(glob.glob('${GPT_OFF}/traces/*.jsonl'))
for t in traces:
    task = pathlib.Path(t).stem.split('_openrouter')[0]
    for line in open(t):
        ev = json.loads(line.strip())
        if ev.get('event_type') == 'scores':
            d = ev['data']
            p = 'PASS' if d['passed'] else 'FAIL'
            print(f\"  {task:35s} {p}  tokens={d.get('total_tokens',0):>7,}\")
"
fi

echo ""
echo "  → t07: lib_off FAILS, lib_on PASSES. Library rescued GPT-5.4."
echo "  → t02/t03: lib_on FAILS, lib_off PASSES. Library caused regressions."
echo ""
read -p "Press Enter to continue..."

# ── Step 4: Confidence trajectories ──
echo ""
echo "── Step 4: Confidence trajectories ──"
echo ""

python3 -c "
import json, glob

print(f\"{'Task':35s} {'Pre':>4s}  {'Sub':>4s}  {'Pass':>5s}  Calibration\")
print('-' * 80)

traces_dir = 'results/eval_20260407_1409/gpt54_lib_on/traces'
import os
if not os.path.isdir(traces_dir):
    traces_dir = 'results/gpt54_full_lib_on/traces'

for f in sorted(glob.glob(f'{traces_dir}/*.jsonl')):
    name = f.split('/')[-1].split('_openrouter')[0]
    pre = sub = None; passed = cal = None
    for line in open(f):
        ev = json.loads(line.strip())
        if ev['event_type'] == 'confidence_checkpoint':
            if ev['data']['stage'] == 'preflight': pre = ev['data']['confidence']
            if ev['data']['stage'] == 'submission': sub = ev['data']['confidence']
        if ev['event_type'] == 'scores':
            passed = ev['data']['passed']; cal = ev['data'].get('calibration_category','?')
    print(f\"{name:35s} {str(pre):>4s}  {str(sub):>4s}  {str(passed):>5s}  {cal}\")
"

echo ""
echo "  → High confidence + FAIL = overconfident failure (calibration gap)"
echo "  → t08: 95 preflight, submits schedule for impossible problem"
echo ""

echo "═══════════════════════════════════════════════════════"
echo " DEMO 2 COMPLETE — transition to Slide 6 (Calibration)"
echo "═══════════════════════════════════════════════════════"
