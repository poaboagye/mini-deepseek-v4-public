#!/usr/bin/env bash
# Step 2 GPU checks G1-G3 for our rollout engine (lab notebook 2026-11-24, "Plan: step 2"; predictions committed there
# before this run). About 15 min on the RTX 3060 Laptop. Output: logs/step2_checks_<RUN_ID>.json and the console log.
# Usage (from MyModel/code):  bash scripts/step2_checks.sh
set -euo pipefail
source "$(dirname "$0")/run_guard.sh" "$@"
cd "$(dirname "$0")/.."
../.venv/bin/python -u scripts/step2_checks.py
