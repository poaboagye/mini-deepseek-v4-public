#!/usr/bin/env bash
# P7 check (lab notebook 2026-11-24, step 1 results): on training batches at T = 1.5 every teacher-trained student was
# closer to its teacher than every no-teacher student; on held-out text at T = 1 it was not. Our KL code agrees with
# MiniMind's to 6 decimals on the same tokens (tests/test_eval_heldout.py), so two causes remain: temperature and text.
# This measures all 12 step-1 teacher:student pairs in a 2 x 2: {held-out, training} text x {T = 1, T = 1.5}.
#   held-out text: dataset/slices/sft_heldout_2k.jsonl (as in step 1)
#   training text: the first 2,000 conversations of dataset/slices/sft_20k.jsonl, which every student trained on
# Same max length (340), fixed SFT form and fp32 logits as step 1. No training; weights are only read.
# Usage (from MyModel/code):  bash scripts/p7_kl_check.sh
set -euo pipefail
source "$(dirname "$0")/run_guard.sh" "$@"
cd "$(dirname "$0")/.."
PY=../.venv/bin/python
MM=third_party/minimind
head -n 2000 "$MM/dataset/slices/sft_20k.jsonl" > "$MM/dataset/slices/sft_20k_first2k.jsonl"

EV=(--model teacher_moe=768x8moe:out/full_sft_768_moe.pth --model teacher_dense=768x8:out/full_sft_768.pth
    --kl_temperature 1 --kl_temperature 1.5)
for s in 0 1 2; do
  for arm in moeT denseT noT; do EV+=(--model "student_${arm}_s$s=512x8:resume:checkpoints/distill_${arm}_s${s}_512_resume.pth"); done
  EV+=(--pair "teacher_moe:student_moeT_s$s" --pair "teacher_moe:student_noT_s$s"
       --pair "teacher_dense:student_denseT_s$s" --pair "teacher_dense:student_noT_s$s")
done
echo "== held-out text ($(date +%H:%M))"
"$PY" scripts/eval_heldout.py --run_id "$RUN_ID" --data dataset/slices/sft_heldout_2k.jsonl --kind sft --max_length 340 \
  "${EV[@]}" --out logs/p7_kl_heldout.json
echo "== training text ($(date +%H:%M))"
"$PY" scripts/eval_heldout.py --run_id "$RUN_ID" --data dataset/slices/sft_20k_first2k.jsonl --kind sft --max_length 340 \
  "${EV[@]}" --out logs/p7_kl_train.json
echo "== done ($(date +%H:%M))"
