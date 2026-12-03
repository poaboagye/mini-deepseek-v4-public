#!/usr/bin/env bash
# Run 2b: Run 2 (learning-rate sweep) re-run with full monitoring (lab notebook, 2026-11-23).
#   1. Neutrality check: 10 steps at 1e-6 with the new code must reproduce Run 2's first 10 steps exactly.
#      If not, a second identical 10-step run decides: identical to the first = the new code changed training (stop);
#      different = the GPU backward pass is not deterministic (continue if step 1 still matches Run 2).
#   2. The sweep: 1e-7, 3e-7, 1e-6, 60 steps each, same config and seed as Run 2.
#   3. Analysis against the predictions in scripts/analyze_run2b.py (written before this run).
# Usage (from MyModel/code):  bash scripts/run2b.sh        (~35 min on the laptop RTX 3060)
set -euo pipefail
cd "$(dirname "$0")/.."
LOGS=../logs
QUERY=timestamp,memory.used,utilization.gpu,temperature.gpu,power.draw,memory.total,enforced.power.limit,clocks.current.sm,clocks.max.sm,clocks_event_reasons.active

run() {  # tag learning_rate steps
  nvidia-smi --query-gpu=$QUERY --format=csv -l 5 > "$LOGS/minimind_gspo_$1_gpu.csv" &
  local smi=$!
  if ! ../.venv/bin/python -u rl/minimind_gspo.py --from_weight full_sft --steps "$3" --batch_size 16 \
      --lr_warmup_updates 5 --learning_rate "$2" --adjust_every 20 --start_tier warmup --tag "$1" \
      > "$LOGS/minimind_gspo_$1.out" 2>&1; then
    kill "$smi" 2>/dev/null || true; echo "run $1 FAILED, see $LOGS/minimind_gspo_$1.out"; exit 1
  fi
  kill "$smi" 2>/dev/null || true
  echo "run $1 done"
}

echo "== 1. neutrality check ($(date +%H:%M))"
run neutral_a 1e-6 10
if ! python3 scripts/analyze_run2b.py neutrality neutral_a; then
  run neutral_b 1e-6 10
  python3 scripts/analyze_run2b.py aa neutral_a neutral_b
fi

echo "== 2. sweep ($(date +%H:%M))"
for lr in 1e-7 3e-7 1e-6; do run "lr_sweep2b_$lr" "$lr" 60; done

echo "== 3. analysis ($(date +%H:%M))"
python3 scripts/analyze_run2b.py sweep 1e-7 3e-7 1e-6 | tee "$LOGS/run2b_analysis.txt"
