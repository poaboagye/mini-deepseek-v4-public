#!/usr/bin/env bash
# Step 3, the on-policy dense GSPO baseline (lab notebook "Plan: step 3", approved 2026-11-24, with the amendments
# recorded after its code review; checks, tests, claims, stop rule and predictions in scripts/analyze_step3.py,
# committed before any run).
#   batch ab: arm A (1e-7, seeds 0 1 2) and arm B (3e-7, seed 0), all four warm-up types; then temperature-1
#             evaluations of the step-0 weights and of each finished run's step-300 weights. About 5 h.
#   batch w:  arm W (1e-7, seeds 0 1 2, "What is N times N?" withheld from training), only if arm A passed in at least
#             2 of 3 seeds and did not stop (checked by the analysis); then its temperature-1 evaluations.
# Every run: Run 3b's configuration with our engine sampling on-policy (temperature 1, no top-k, no top-p), 300 steps,
# evaluation every 50 steps at the unchanged protocol (0.8 / 50 / 0.85), every answer and the weights saved.
# Stop rule: a run that fails (e.g. out of memory), or whose log shows a crash alert or 10 or more sampler-learner
# mismatch-alert steps, stops its arm (logs/step3_stopped_<arm>.txt); the batch goes on with the other arms.
# The script refuses to start if any log it would write exists: nothing is overwritten, and no older log can mix in.
# Do not edit anything under code/ while it runs: every later run would record git_dirty and fail check K3.
# Start it in tmux or with nohup: closing the terminal ends it. Logs: logs/minimind_gspo_step3_*.
# Usage (from MyModel/code):  bash scripts/step3.sh ab      then, after its analysis:  bash scripts/step3.sh w
set -euo pipefail
case "${1:-}" in ab|w) ;; *) echo "usage: bash scripts/step3.sh ab|w"; exit 2 ;; esac
source "$(dirname "$0")/run_guard.sh" "$@"
cd "$(dirname "$0")/.."
LOGS=../logs
BATCH=$1
MUL="What is N times N?"
QUERY=timestamp,memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.current.sm,clocks_event_reasons.active
COMMON=(--from_weight full_sft --steps 300 --batch_size 16 --lr_warmup_updates 5 --adjust_every 20 --start_tier warmup
        --engine ours --temperature 1 --top_k 0 --top_p 1 --deterministic on
        --eval_every 50 --eval_samples 8 --save_eval_answers --save_eval_weights)
T1=(--steps 0 --engine ours --temperature 1 --top_k 0 --top_p 1 --eval_temperature 1 --eval_top_k 0 --eval_top_p 1
    --eval_every 1 --eval_samples 8 --save_eval_answers --deterministic on)
if [ "$BATCH" = ab ]; then RUNS="A_s0 A_s1 A_s2 B_s0"; T1_NAMES="step0 $RUNS"; else RUNS="W_s0 W_s1 W_s2"; T1_NAMES="$RUNS"; fi

for name in $RUNS; do                      # refuse to overwrite: every log and weight file this batch writes must be new
  for f in "$LOGS/minimind_gspo_step3_$name.jsonl" "$LOGS/step3_stopped_${name%%_*}.txt" \
           "third_party/minimind/out/gspo_step3_${name}_s300_768.pth"; do
    if [ -e "$f" ]; then echo "step3: $f exists; refusing to overwrite (move it aside first)"; exit 1; fi
  done
done
for name in $T1_NAMES; do
  if [ -e "$LOGS/minimind_gspo_step3_t1_$name.jsonl" ]; then
    echo "step3: $LOGS/minimind_gspo_step3_t1_$name.jsonl exists; refusing to overwrite"; exit 1
  fi
done

train() {  # arm, rate, seed, then extra trainer arguments; returns non-zero if the run failed
  local arm=$1 lr=$2 seed=$3
  shift 3
  local tag="step3_${arm}_s${seed}"
  echo "== $tag ($(date +%H:%M:%S))"
  timeout 3h nvidia-smi --query-gpu=$QUERY --format=csv -l 5 > "$LOGS/minimind_gspo_${tag}_gpu.csv" &
  local smi=$! rc=0
  ../.venv/bin/python -u rl/minimind_gspo.py "${COMMON[@]}" --learning_rate "$lr" --seed "$seed" --tag "$tag" \
    --save_weight "gspo_$tag" "$@" > "$LOGS/minimind_gspo_${tag}.out" 2>&1 || rc=$?
  kill "$smi" 2>/dev/null || true
  return $rc
}

run_arm() {  # arm, rate, seeds, then extra trainer arguments; applies the stop rule after each run
  local arm=$1 lr=$2 seeds=$3
  shift 3
  local seed rc
  for seed in $seeds; do
    if ! train "$arm" "$lr" "$seed" "$@"; then
      echo "step3_${arm}_s${seed}: the run failed (see its .out): arm $arm stopped" | tee "$LOGS/step3_stopped_$arm.txt"
      return 0
    fi
    rc=0; python3 scripts/analyze_step3.py --stop_check "$arm" "$seed" || rc=$?
    if [ "$rc" = 3 ]; then
      python3 scripts/analyze_step3.py --stop_check "$arm" "$seed" > "$LOGS/step3_stopped_$arm.txt" || true
      echo "arm $arm stopped by the plan's stop rule"; return 0
    elif [ "$rc" != 0 ]; then
      echo "step3: the stop check failed (exit $rc)"; exit 1
    fi
  done
}

evaluate_t1() {  # name, weights (MiniMind's out/<weights>_768.pth)
  local tag="step3_t1_$1"
  echo "== $tag ($(date +%H:%M:%S))"
  if ! ../.venv/bin/python -u rl/minimind_gspo.py "${T1[@]}" --from_weight "$2" --tag "$tag" \
      > "$LOGS/minimind_gspo_${tag}.out" 2>&1; then
    echo "evaluation $tag FAILED, see $LOGS/minimind_gspo_${tag}.out"
  fi
}

if [ "$BATCH" = ab ]; then
  run_arm A 1e-7 "0 1 2"
  run_arm B 3e-7 "0"
  evaluate_t1 step0 full_sft
else
  rc=0; python3 scripts/analyze_step3.py --w_condition || rc=$?
  if [ "$rc" = 3 ]; then echo "arm W does not run: the plan's condition is not met"; exit 0; fi
  if [ "$rc" != 0 ]; then echo "step3: the W condition check failed (exit $rc); not running arm W"; exit 1; fi
  run_arm W 1e-7 "0 1 2" --withhold_template "$MUL"
fi
for name in $RUNS; do                      # temperature 1: only runs that saved step-300 weights
  if [ -e "third_party/minimind/out/gspo_step3_${name}_s300_768.pth" ]; then
    evaluate_t1 "$name" "gspo_step3_${name}_s300"
  fi
done
python3 scripts/analyze_step3.py --out "$LOGS/step3_analysis_$BATCH.json" | tee "$LOGS/step3_analysis_$BATCH.txt"
