#!/usr/bin/env bash
# Item 13: will MiniMind's MoE fit on the 6 GB card, and do the memory savings leave the training maths unchanged?
# (lab notebook 2026-11-24, "Plan: item 13", approved, with its amendments; checks, the decision rule and predictions
# Q1-Q4 are in scripts/analyze_item13.py, committed before this runs.) About 50 min on the laptop GPU.
#   M1  dense, step 3's configuration (arm A, seed 0) for 30 steps, savings off and then all on: neutrality, and a
#       replay of step 3's A seed 0 over steps 1-30
#   M2  scripts/memory_probe.py, dense and MoE, savings none / free / free + expandable / all (the fit table)
#   M3  the MoE in the trainer, 10 steps with every saving on, twice (it runs, logs its expert load, repeats
#       exactly); then once without checkpointing (M3c: checkpointing's neutrality on the MoE, if it fits)
# Every run sets the allocator explicitly: PyTorch 2.11 reads PYTORCH_CUDA_ALLOC_CONF and PYTORCH_ALLOC_CONF, so both
# are unset unless a run asks for expandable segments (a value exported in the shell must not leak into the "off" runs).
# A run that fails is recorded in logs/item13_failed.txt and the batch goes on; the analysis reports missing data.
# Refuses to start if any file it would write exists. Do not edit code/ while it runs (later runs would be dirty).
# Start it in tmux or with nohup: closing the terminal ends it.
# Usage (from MyModel/code):  bash scripts/item13_checks.sh
set -euo pipefail
source "$(dirname "$0")/run_guard.sh" "$@"
cd "$(dirname "$0")/.."
LOGS=../logs
PY=../.venv/bin/python
EXPANDABLE="expandable_segments:True"
QUERY=timestamp,memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.current.sm,clocks_event_reasons.active
STEP3=(--from_weight full_sft --batch_size 16 --lr_warmup_updates 5 --adjust_every 20 --start_tier warmup
       --engine ours --temperature 1 --top_k 0 --top_p 1 --deterministic on --learning_rate 1e-7 --seed 0)
M1=("${STEP3[@]}" --steps 30 --eval_every 50 --eval_samples 8)          # step 3's evaluation: the same training pool
M3=("${STEP3[@]}" --use_moe 1 --steps 10 --free_grads)
SAVINGS=(none free free_exp all)
RUNS=(m1_off m1_on m3_a m3_b m3_c)
PROBES=(dense_none dense_free dense_free_exp dense_all moe_none moe_free moe_free_exp moe_all)

for f in "$LOGS"/item13_failed.txt "$LOGS"/item13_analysis.{json,txt}; do
  if [ -e "$f" ]; then echo "item13: $f exists; refusing to overwrite (move it aside first)"; exit 1; fi
done
for r in "${RUNS[@]}"; do
  for f in "$LOGS/minimind_gspo_item13_$r".{jsonl,out} "$LOGS/minimind_gspo_item13_${r}_gpu.csv"; do
    if [ -e "$f" ]; then echo "item13: $f exists; refusing to overwrite (move it aside first)"; exit 1; fi
  done
done
for p in "${PROBES[@]}"; do
  for f in "$LOGS/item13_probe_$p".{json,out} "$LOGS/item13_probe_${p}_gpu.csv"; do
    if [ -e "$f" ]; then echo "item13: $f exists; refusing to overwrite (move it aside first)"; exit 1; fi
  done
done

monitor() {  # file: a GPU trace every 5 s; prints the monitor's process id
  timeout 1h nvidia-smi --query-gpu=$QUERY --format=csv -l 5 > "$1" &
  echo $!
}

with_alloc() {  # allocator setting ("" for PyTorch's default), then the command
  local alloc=$1
  shift
  if [ -n "$alloc" ]; then
    env -u PYTORCH_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF="$alloc" "$@"
  else
    env -u PYTORCH_ALLOC_CONF -u PYTORCH_CUDA_ALLOC_CONF "$@"
  fi
}

train() {  # tag, allocator setting, then trainer arguments
  local tag=$1 alloc=$2 smi rc=0
  shift 2
  echo "== $tag ($(date +%H:%M:%S))"
  smi=$(monitor "$LOGS/minimind_gspo_${tag}_gpu.csv")
  with_alloc "$alloc" "$PY" -u rl/minimind_gspo.py "$@" --tag "$tag" > "$LOGS/minimind_gspo_$tag.out" 2>&1 || rc=$?
  kill "$smi" 2>/dev/null || true
  if [ "$rc" != 0 ]; then echo "$tag failed (exit $rc); see $LOGS/minimind_gspo_$tag.out" | tee -a "$LOGS/item13_failed.txt"; fi
}

probe() {  # model (dense|moe), savings (none|free|free_exp|all)
  local model=$1 savings=$2 alloc="" flags=() smi rc=0 tag="item13_probe_$1_$2" moe=0
  case $savings in
    free) flags=(--free_grads) ;;
    free_exp) flags=(--free_grads); alloc=$EXPANDABLE ;;
    all) flags=(--free_grads --grad_checkpoint); alloc=$EXPANDABLE ;;
  esac
  [ "$model" = moe ] && moe=1
  echo "== $tag ($(date +%H:%M:%S))"
  smi=$(monitor "$LOGS/${tag}_gpu.csv")
  with_alloc "$alloc" "$PY" -u scripts/memory_probe.py --use_moe "$moe" "${flags[@]}" --out "$LOGS/$tag.json" \
    > "$LOGS/$tag.out" 2>&1 || rc=$?
  kill "$smi" 2>/dev/null || true
  if [ "$rc" != 0 ]; then echo "$tag failed (exit $rc); see $LOGS/$tag.out" | tee -a "$LOGS/item13_failed.txt"; fi
}

train item13_m1_off "" "${M1[@]}"
train item13_m1_on "$EXPANDABLE" "${M1[@]}" --free_grads --grad_checkpoint
for model in dense moe; do
  for savings in "${SAVINGS[@]}"; do probe "$model" "$savings"; done
done
train item13_m3_a "$EXPANDABLE" "${M3[@]}" --grad_checkpoint
train item13_m3_b "$EXPANDABLE" "${M3[@]}" --grad_checkpoint
train item13_m3_c "$EXPANDABLE" "${M3[@]}"
python3 scripts/analyze_item13.py --out "$LOGS/item13_analysis.json" | tee "$LOGS/item13_analysis.txt"
