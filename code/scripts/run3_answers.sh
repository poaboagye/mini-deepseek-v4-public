#!/usr/bin/env bash
# Run 3 follow-up, step 1: read the held-out answers (plan: lab notebook 2026-11-23 18:10). About 25 min, $0.
#   1. Neutrality check: with evaluation off, the new code reproduces Run 2's first 10 steps at 1e-6 exactly.
#   2. Run 3 again to step 50 (same config and seed), now writing every held-out answer and saving the weights at the
#      step-50 evaluation. It must reproduce Run 3's steps 1-50 and its evaluations at steps 0 and 50 exactly.
#   3. Evaluation only (--steps 0) of Run 3's saved step-300 weights, writing every answer. It must reproduce Run 3's
#      step-300 evaluation exactly.
#   4. The weights saved at the step-50 evaluation must equal the final save.
#   5. Answer analysis (scripts/analyze_answers.py), saved in logs/run3_answers_analysis.txt.
# Any failed check stops the script.
# Usage (from MyModel/code):  bash scripts/run3_answers.sh
set -euo pipefail
cd "$(dirname "$0")/.."
LOGS=../logs
OUT=third_party/minimind/out
QUERY=timestamp,memory.used,utilization.gpu,temperature.gpu,power.draw,memory.total,enforced.power.limit,clocks.current.sm,clocks.max.sm,clocks_event_reasons.active
TRAIN=(--batch_size 16 --lr_warmup_updates 5 --learning_rate 1e-6 --adjust_every 20 --start_tier warmup)
EVAL=(--eval_every 50 --eval_n 200 --eval_samples 8 --save_eval_answers)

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
run neutral_answers --from_weight full_sft "${TRAIN[@]}" --steps 10
python3 scripts/analyze_run2b.py neutrality neutral_answers

echo "== 2. Run 3 to step 50, every answer written ($(date +%H:%M))"
run run3_repro50 --from_weight full_sft "${TRAIN[@]}" --steps 50 "${EVAL[@]}" --save_eval_weights \
  --save_weight gspo_run3_repro50

echo "== 3. Run 3's step-300 weights, evaluation only ($(date +%H:%M))"
run run3_s300_eval --from_weight gspo_run3 "${TRAIN[@]}" --steps 0 "${EVAL[@]}"

echo "== 4. weights saved at the step-50 evaluation vs the final save"
../.venv/bin/python - "$OUT/gspo_run3_repro50_s50_768.pth" "$OUT/gspo_run3_repro50_768.pth" <<'EOF'
import sys
import torch
a, b = (torch.load(path, map_location="cpu") for path in sys.argv[1:3])
same = a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
print("C5 step-50 save == final save:", "IDENTICAL" if same else "DIFFERENT")
sys.exit(0 if same else 3)
EOF

echo "== 5. answer analysis ($(date +%H:%M))"
python3 scripts/analyze_answers.py | tee "$LOGS/run3_answers_analysis.txt"
