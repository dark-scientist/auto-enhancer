#!/bin/bash
# Autonomous prompt optimization loop
# Usage: bash run_loop.sh 50   (runs 50 experiments)
# The coding agent (Claude Code / Codex / Kiro) handles edits to prompt.py between runs.

EXPERIMENTS=${1:-20}

echo "Starting autonomous prompt optimization — $EXPERIMENTS experiments planned."
echo "Press Ctrl+C to stop at any time."
echo ""

for i in $(seq 1 $EXPERIMENTS); do
    echo "=== Experiment $i / $EXPERIMENTS ==="
    python evaluate.py
    echo ""
    # Brief pause to let the agent read the results and edit prompt.py
    sleep 2
done

echo "=== Loop complete. Check results.json and program.md for the experiment log. ==="
