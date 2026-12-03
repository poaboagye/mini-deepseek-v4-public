#!/usr/bin/env bash
# Determinism diagnostic (plan: lab notebook 2026-11-23 18:59). About 35 min, $0.
#   D1. Run 3's config, 10 steps, PyTorch deterministic mode in warn-only form: lists each kernel used that has no
#       deterministic version.
#   D2. The 18:21 replay again with the same code and flags (only the tag and weight prefix differ). Identical to the
#       first replay = its drift from Run 3 came from the code change; different = run-to-run randomness.
#   D3. Run 3's config to step 45 with deterministic mode on, twice (evaluation off): the two must be identical. If
#       deterministic mode stops at a kernel, the script goes on to the analysis.
#   D4. scripts/analyze_determinism.py, saved in logs/determinism_analysis.txt.
# Usage (from MyModel/code):  bash scripts/determinism_check.sh
set -euo pipefail
cd "$(dirname "$0")/.."
LOGS=../logs
QUERY=timestamp,memory.used,utilization.gpu,temperature.gpu,power.draw,memory.total,enforced.power.limit,clocks.current.sm,clocks.max.sm,clocks_event_reasons.active
TRAIN=(--from_weight full_sft --batch_size 16 --lr_warmup_updates 5 --learning_rate 1e-6 --adjust_every 20 --start_tier warmup)
EVAL=(--eval_every 50 --eval_n 200 --eval_samples 8 --save_eval_answers)

run() {  # tag, then extra trainer arguments; returns non-zero if the trainer fails
  local tag=$1; shift
  nvidia-smi --query-gpu=$QUERY --format=csv -l 5 > "$LOGS/minimind_gspo_${tag}_gpu.csv" &
  local smi=$! status=0
  ../.venv/bin/python -u rl/minimind_gspo.py --tag "$tag" "$@" > "$LOGS/minimind_gspo_${tag}.out" 2>&1 || status=$?
  kill "$smi" 2>/dev/null || true
  if [ "$status" -ne 0 ]; then echo "run $tag FAILED (exit $status), see $LOGS/minimind_gspo_${tag}.out"; return 1; fi
  echo "run $tag done"
}

echo "== D1. warn-only listing, 10 steps ($(date +%H:%M))"
run det_warn "${TRAIN[@]}" --steps 10 --deterministic warn

echo "== D2. the 18:21 replay again ($(date +%H:%M))"
run run3_repro50_b "${TRAIN[@]}" --steps 50 "${EVAL[@]}" --save_eval_weights --save_weight gspo_run3_repro50_b

echo "== D3. deterministic mode on, twice ($(date +%H:%M))"
run det_on_a "${TRAIN[@]}" --steps 45 --deterministic on && run det_on_b "${TRAIN[@]}" --steps 45 --deterministic on \
  || echo "D3 stopped early (deterministic mode on)"

echo "== D4. analysis ($(date +%H:%M))"
python3 scripts/analyze_determinism.py | tee "$LOGS/determinism_analysis.txt"
