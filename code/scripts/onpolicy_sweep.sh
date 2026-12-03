#!/usr/bin/env bash
# On-policy learning-rate sweep (Day-1 plan item 9; lab notebook "Plan: on-policy learning-rate sweep", approved
# 2026-11-24, with its rule and predictions in scripts/analyze_onpolicy_sweep.py, committed before this run).
#   Run 2's configuration (16 prompts x 8 answers, 4 mini-batches, 5-update warm-up, beta 0.01, clip 3e-4 / 4e-4, up
#   to 256 new tokens, warm-up tier, adjust every 20 steps, fp32, deterministic), 60 steps per rate, evaluation off,
#   with our rollout engine sampling on-policy (temperature 1, no top-k, no top-p).
#   The rates 1e-7, 3e-7 and 1e-6 run first; then the analysis says what the rule needs next (a higher rate at the
#   edge, or a second seed for a close call) until it reports a chosen rate or a stop. At most 4 extra runs.
# About 12 min per run (60 steps x ~11 s; see the plan). Logs: logs/minimind_gspo_onpolicy_sweep_<lr>_s<seed>.*
# Usage (from MyModel/code):  bash scripts/onpolicy_sweep.sh
set -euo pipefail
source "$(dirname "$0")/run_guard.sh" "$@"
cd "$(dirname "$0")/.."
LOGS=../logs
QUERY=timestamp,memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.current.sm,clocks_event_reasons.active

run_rate() {  # rate, seed
  local lr=$1 seed=$2 tag="onpolicy_sweep_${1}_s${2}"
  echo "== $tag ($(date +%H:%M:%S))"
  nvidia-smi --query-gpu=$QUERY --format=csv -l 5 > "$LOGS/minimind_gspo_${tag}_gpu.csv" &
  local smi=$!
  if ! ../.venv/bin/python -u rl/minimind_gspo.py --from_weight full_sft --steps 60 --batch_size 16 \
      --lr_warmup_updates 5 --learning_rate "$lr" --adjust_every 20 --start_tier warmup \
      --engine ours --temperature 1 --top_k 0 --top_p 1 --deterministic on --seed "$seed" --tag "$tag" \
      > "$LOGS/minimind_gspo_${tag}.out" 2>&1; then
    kill "$smi" 2>/dev/null || true
    echo "run $tag FAILED, see $LOGS/minimind_gspo_${tag}.out"; exit 1
  fi
  kill "$smi" 2>/dev/null || true
}

for lr in 1e-7 3e-7 1e-6; do run_rate "$lr" 0; done
for extra in 1 2 3 4; do
  decision=$(python3 scripts/analyze_onpolicy_sweep.py --decide | tail -1)
  echo "rule: $decision"
  read -r _ action rate seed <<< "$decision"
  if [ "$action" != "RUN" ]; then break; fi
  run_rate "$rate" "$seed"
done
python3 scripts/analyze_onpolicy_sweep.py | tee "$LOGS/onpolicy_sweep_analysis.txt"
