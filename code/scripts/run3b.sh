#!/usr/bin/env bash
# Run 3b: Run 3 repeated with seed 1 and every fix (plan: lab notebook 2026-11-23 19:06). About 75 min, $0.
#   1. Neutrality check: the current code, evaluation and deterministic mode off, reproduces Run 2's first 10 steps.
#   2. Run 3b: Run 3's training config with --seed 1, every held-out answer and the weights saved at each evaluation,
#      and deterministic mode as the plan sets it (from the 18:59 diagnostic).
#   3. The analysis fixed before the run (scripts/analyze_run3b.py), saved in logs/run3b_analysis.txt.
# Usage (from MyModel/code):  bash scripts/run3b.sh
set -euo pipefail
cd "$(dirname "$0")/.."
LOGS=../logs
DETERMINISTIC=on   # set by the plan from the 18:59 diagnostic; must match EXPECTED_DETERMINISTIC in analyze_run3b.py
QUERY=timestamp,memory.used,utilization.gpu,temperature.gpu,power.draw,memory.total,enforced.power.limit,clocks.current.sm,clocks.max.sm,clocks_event_reasons.active
TRAIN=(--from_weight full_sft --batch_size 16 --lr_warmup_updates 5 --learning_rate 1e-6 --adjust_every 20 --start_tier warmup)

run() {  # tag, then extra trainer arguments
  local tag=$1; shift
  nvidia-smi --query-gpu=$QUERY --format=csv -l 5 > "$LOGS/minimind_gspo_${tag}_gpu.csv" &
  local smi=$!
  if ! ../.venv/bin/python -u rl/minimind_gspo.py --tag "$tag" "$@" > "$LOGS/minimind_gspo_${tag}.out" 2>&1; then
    kill "$smi" 2>/dev/null || true; echo "run $tag FAILED, see $LOGS/minimind_gspo_${tag}.out"; exit 1
  fi
  kill "$smi" 2>/dev/null || true
  echo "run $tag done"
}

echo "== 1. neutrality check ($(date +%H:%M))"
run neutral_run3b "${TRAIN[@]}" --steps 10
python3 scripts/analyze_run2b.py neutrality neutral_run3b

echo "== 2. Run 3b ($(date +%H:%M))"
run run3b_1e-6 "${TRAIN[@]}" --steps 300 --seed 1 --eval_every 50 --eval_n 200 --eval_samples 8 \
  --save_eval_answers --save_eval_weights --save_weight gspo_run3b --deterministic "$DETERMINISTIC"

echo "== 3. analysis ($(date +%H:%M))"
python3 scripts/analyze_run3b.py run3b_1e-6 | tee "$LOGS/run3b_analysis.txt"
