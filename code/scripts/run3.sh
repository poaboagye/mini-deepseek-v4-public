#!/usr/bin/env bash
# Run 3: held-out learning test for GSPO on MiniMind (plan and predictions: lab notebook, 2026-11-23 15:37).
#   1. Neutrality check: the new evaluation code, with evaluation off, must reproduce Run 2's first 10 steps at 1e-6
#      exactly (training is deterministic on this GPU, Run 2b). Any difference stops the script.
#   2. Run 3: 1e-6, 300 steps, evaluation every 50 steps on 200 held-out problems x 8 samples (fixed seed; step 0
#      evaluated twice as a seed check), final weights saved in fp32.
#   3. Analysis against the predictions written before the run (scripts/analyze_run3.py).
# Usage (from MyModel/code):  bash scripts/run3.sh        (~75 min on the laptop RTX 3060)
set -euo pipefail
cd "$(dirname "$0")/.."
LOGS=../logs
QUERY=timestamp,memory.used,utilization.gpu,temperature.gpu,power.draw,memory.total,enforced.power.limit,clocks.current.sm,clocks.max.sm,clocks_event_reasons.active
COMMON=(--from_weight full_sft --batch_size 16 --lr_warmup_updates 5 --learning_rate 1e-6 --adjust_every 20 --start_tier warmup)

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
run neutral_run3 "${COMMON[@]}" --steps 10
python3 scripts/analyze_run2b.py neutrality neutral_run3

echo "== 2. Run 3 ($(date +%H:%M))"
run run3_1e-6 "${COMMON[@]}" --steps 300 --eval_every 50 --eval_n 200 --eval_samples 8 --save_weight gspo_run3

echo "== 3. analysis ($(date +%H:%M))"
python3 scripts/analyze_run3.py run3_1e-6 | tee "$LOGS/run3_analysis.txt"
