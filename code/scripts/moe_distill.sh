#!/usr/bin/env bash
# Rest of Day 1, step 1 (plan: lab notebook 2026-11-23 20:00, agreed 20:04; fixes from the independent review of
# 2026-11-24). Any failure stops the script.
#   0. Guards (scripts/run_guard.sh): sleep blocked, GPU idle, code/ and the notebook committed. A run header (logs/moe_distill_run.json)
#      records the run id, commit, versions, seeds and batch settings; every log and result carries the run id.
#   1. Teachers: the MoE teacher is downloaded from a pinned Hugging Face revision (to a .part file, then moved), both
#      teachers' sha256 are checked, and both are loaded strictly and scored on 50 held-out conversations. The MoE
#      teacher must score below 2.0 nats/token and within 0.5 of the dense teacher, which catches weights that load but
#      route or map wrongly (MiniMind's own loader would accept mismatched keys silently).
#   2. Held-out slices that no run trains on: SFT lines 20,001-22,000; pretraining lines 20,001-21,000.
#   3. Distillation first (it needs only the released teachers): a 512 x 8 dense student from scratch on the validated
#      pretraining recipe (LR 5e-4, cosine, no warm-up, 128 sequences per update as 16 x 8, one epoch), in three arms
#      (MoE teacher, dense teacher, no teacher), each with every seed in DISTILL_SEEDS (MiniMind's 42 + offset).
#   4. Pretraining slice, dense then MoE, identical micro-batching; 5. SFT slice, dense then MoE, identical micro-batching.
#   6. Held-out evaluation (scripts/eval_heldout.py), then the analysis (scripts/analyze_moe_distill.py).
# Every MiniMind trainer runs unmodified under scripts/run_deterministic.py (PyTorch deterministic mode).
# Usage (from MyModel/code):  bash scripts/moe_distill.sh
set -euo pipefail
# Blocks sleep, refuses a busy GPU or uncommitted code/notebook, records start/end/suspend, exports RUN_ID.
source "$(dirname "$0")/run_guard.sh" "$@"
cd "$(dirname "$0")/.."
CODE=$(pwd); ROOT=$(cd .. && pwd); LOGS=$ROOT/logs; MM=$CODE/third_party/minimind; PY=$ROOT/.venv/bin/python

# --- settings fixed by the plan (lab notebook 2026-11-23 20:00); seed counts decided 2026-11-24 ---
DISTILL_SEEDS="0 1 2"     # seed offsets per distillation arm: 3, for the claim rule (decided 2026-11-24)
PRE_SEEDS="0"             # dense and MoE slices: 1 run each, descriptive (decided 2026-11-24)
PRE_MICRO=8;  PRE_ACCUM=16    # pretraining micro-batch x accumulation, both models (V2 may change both to 4 x 32)
SFT_MICRO=4;  SFT_ACCUM=4     # SFT micro-batch x accumulation, both models
REV=edba70ec15e06bc4280fbb96ac3383d73a7eab91   # jingyaogong/minimind-3-pytorch revision, 2026-11-23
MOE_SHA=a050020ea6d1b9e824693d0db525b1a0a8b40f36a934ea8d89da161368f20cc1
DENSE_SHA=5b8c49f6c9d965092e651cafeeaeb8705558632b3fd4ac8ab319cbc5a3cbc4a0
QUERY=timestamp,memory.used,utilization.gpu,temperature.gpu,power.draw,memory.total,enforced.power.limit,clocks.current.sm,clocks.max.sm,clocks_event_reasons.active

echo "== 0. guards and run header ($(date +%H:%M))"
"$PY" - "$LOGS/moe_distill_run.json" <<EOF
import json, subprocess, sys, torch
git = lambda *a: subprocess.run(["git", "-C", "$ROOT", *a], capture_output=True, text=True).stdout.strip()
json.dump({"run_id": "$RUN_ID", "git_commit": git("rev-parse", "--short", "HEAD"), "started": "$(date '+%Y-%m-%d %H:%M:%S')",
           "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
           "distill_seeds": "$DISTILL_SEEDS".split(), "pre_seeds": "$PRE_SEEDS".split(),
           "pretrain_micro_x_accum": [$PRE_MICRO, $PRE_ACCUM], "sft_micro_x_accum": [$SFT_MICRO, $SFT_ACCUM],
           "hf_revision": "$REV"}, open(sys.argv[1], "w"), indent=1)
EOF
echo "run id $RUN_ID"

minimind() {  # tag, seed offset, trainer script, then its arguments; runs from MiniMind's trainer directory
  local tag=$1 offset=$2 script=$3; shift 3
  nvidia-smi --query-gpu=$QUERY --format=csv -l 5 > "$LOGS/minimind_${tag}_gpu.csv" &
  local smi=$! status=0
  (cd "$MM/trainer" && "$PY" -u "$CODE/scripts/run_deterministic.py" --seed_offset "$offset" "$script" "$@") \
    > "$LOGS/minimind_${tag}.log" 2>&1 || status=$?
  kill "$smi" 2>/dev/null || true
  if [ "$status" -ne 0 ]; then echo "$tag FAILED (exit $status), see $LOGS/minimind_${tag}.log"; exit 1; fi
  echo "$tag done ($(date +%H:%M))"
}

echo "== 1. teachers"
if [ ! -f "$MM/out/full_sft_768_moe.pth" ]; then
  curl -fL -o "$MM/out/full_sft_768_moe.pth.part" \
    "https://huggingface.co/jingyaogong/minimind-3-pytorch/resolve/$REV/full_sft_768_moe.pth"
  mv "$MM/out/full_sft_768_moe.pth.part" "$MM/out/full_sft_768_moe.pth"
fi
echo "$MOE_SHA  $MM/out/full_sft_768_moe.pth" | sha256sum -c -
echo "$DENSE_SHA  $MM/out/full_sft_768.pth" | sha256sum -c -

echo "== 2. held-out slices"
sed -n '20001,22000p' "$MM/dataset/sft_t2t_mini.jsonl" > "$MM/dataset/slices/sft_heldout_2k.jsonl"
sed -n '20001,21000p' "$MM/dataset/pretrain_t2t_mini.jsonl" > "$MM/dataset/slices/pretrain_heldout_1k.jsonl"
head -n 50 "$MM/dataset/slices/sft_heldout_2k.jsonl" > "$MM/dataset/slices/sft_heldout_50.jsonl"
cmp <(head -n 20000 "$MM/dataset/sft_t2t_mini.jsonl") "$MM/dataset/slices/sft_20k.jsonl"        # training slices are
cmp <(head -n 20000 "$MM/dataset/pretrain_t2t_mini.jsonl") "$MM/dataset/slices/pretrain_20k.jsonl"  # lines 1-20,000

"$PY" scripts/eval_heldout.py --run_id "$RUN_ID" --data dataset/slices/sft_heldout_50.jsonl --kind sft --max_length 340 \
  --model teacher_moe=768x8moe:out/full_sft_768_moe.pth --model teacher_dense=768x8:out/full_sft_768.pth \
  --out logs/teacher_check.json
python3 - "$LOGS/teacher_check.json" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1]))["models"]
moe, dense = m["teacher_moe"]["ce_per_token"], m["teacher_dense"]["ce_per_token"]
ok = moe < 2.0 and abs(moe - dense) < 0.5
print(f"teacher check: MoE {moe:.4f}, dense {dense:.4f} nats/token -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
EOF

echo "== 3. distillation ($(date +%H:%M))"
# 16 x 8, not 32 x 4: 32 x 4 ran out of GPU memory in check V3 (2026-11-24); the effective batch stays 128.
DIS=(--data_path ../dataset/slices/sft_20k.jsonl --epochs 1 --batch_size 16 --accumulation_steps 8 \
  --learning_rate 5e-4 --warmup_ratio 0.0 --max_seq_len 340 --num_workers 2 --log_interval 50 --save_interval 100000 \
  --student_hidden_size 512 --student_num_layers 8 --student_use_moe 0 --from_student_weight none \
  --teacher_hidden_size 768 --teacher_num_layers 8 --from_teacher_weight full_sft --temperature 1.5)
for s in $DISTILL_SEEDS; do
  minimind "distill_moeT_s$s" "$s" train_distillation.py "${DIS[@]}" --teacher_use_moe 1 --alpha 0.5 --save_weight "distill_moeT_s$s"
  minimind "distill_denseT_s$s" "$s" train_distillation.py "${DIS[@]}" --teacher_use_moe 0 --alpha 0.5 --save_weight "distill_denseT_s$s"
  minimind "distill_noT_s$s" "$s" train_distillation.py "${DIS[@]}" --teacher_use_moe 0 --alpha 1.0 --save_weight "distill_noT_s$s"
done

echo "== 4. pretraining slice, dense then MoE, ${PRE_MICRO} x ${PRE_ACCUM} for both"
for s in $PRE_SEEDS; do
  PRE=(--data_path ../dataset/slices/pretrain_20k.jsonl --epochs 1 --num_workers 2 --save_interval 100000 \
    --batch_size "$PRE_MICRO" --accumulation_steps "$PRE_ACCUM" --log_interval 100 --save_weight "pretrain_det_s$s")
  minimind "dense_pretrain_det_s$s" "$s" train_pretrain.py "${PRE[@]}" --use_moe 0
  minimind "moe_pretrain_det_s$s" "$s" train_pretrain.py "${PRE[@]}" --use_moe 1
done

echo "== 5. SFT slice, dense then MoE, ${SFT_MICRO} x ${SFT_ACCUM} for both"
for s in $PRE_SEEDS; do
  SFT=(--data_path ../dataset/slices/sft_20k.jsonl --from_weight "pretrain_det_s$s" --save_weight "sft_det_s$s" --epochs 1 \
    --max_seq_len 512 --num_workers 2 --save_interval 100000 --batch_size "$SFT_MICRO" --accumulation_steps "$SFT_ACCUM" \
    --log_interval 200)
  minimind "dense_sft_det_s$s" "$s" train_full_sft.py "${SFT[@]}" --use_moe 0
  minimind "moe_sft_det_s$s" "$s" train_full_sft.py "${SFT[@]}" --use_moe 1
done

echo "== 6. held-out evaluation ($(date +%H:%M))"
for s in $PRE_SEEDS; do
  "$PY" scripts/eval_heldout.py --run_id "$RUN_ID" --data dataset/slices/pretrain_heldout_1k.jsonl --kind pretrain \
    --max_length 340 --model "dense=768x8:resume:checkpoints/pretrain_det_s${s}_768_resume.pth" \
    --model "moe=768x8moe:resume:checkpoints/pretrain_det_s${s}_768_moe_resume.pth" --compare moe:dense \
    --out "logs/heldout_pretrain_det_s$s.json"
  "$PY" scripts/eval_heldout.py --run_id "$RUN_ID" --data dataset/slices/sft_heldout_2k.jsonl --kind sft \
    --max_length 512 --train_data dataset/slices/sft_20k.jsonl \
    --model "dense=768x8:resume:checkpoints/sft_det_s${s}_768_resume.pth" \
    --model "moe=768x8moe:resume:checkpoints/sft_det_s${s}_768_moe_resume.pth" --compare moe:dense \
    --out "logs/heldout_sft_det_s$s.json"
done
EV=(--model teacher_moe=768x8moe:out/full_sft_768_moe.pth --model teacher_dense=768x8:out/full_sft_768.pth)
for s in $DISTILL_SEEDS; do
  for arm in moeT denseT noT; do EV+=(--model "student_${arm}_s$s=512x8:resume:checkpoints/distill_${arm}_s${s}_512_resume.pth"); done
  EV+=(--pair "teacher_moe:student_moeT_s$s" --pair "teacher_moe:student_noT_s$s"
       --pair "teacher_dense:student_denseT_s$s" --pair "teacher_dense:student_noT_s$s"
       --compare "student_moeT_s$s:student_noT_s$s" --compare "student_denseT_s$s:student_noT_s$s"
       --compare "student_moeT_s$s:student_denseT_s$s")
done
FIRST=${DISTILL_SEEDS%% *}   # fp16-save check on the first seed of each arm
for arm in moeT denseT noT; do
  EV+=(--model "student_${arm}_s${FIRST}_fp16=512x8:out/distill_${arm}_s${FIRST}_512.pth"
       --compare "student_${arm}_s${FIRST}_fp16:student_${arm}_s$FIRST")
done
"$PY" scripts/eval_heldout.py --run_id "$RUN_ID" --data dataset/slices/sft_heldout_2k.jsonl --kind sft --max_length 340 \
  --train_data dataset/slices/sft_20k.jsonl "${EV[@]}" --out logs/heldout_distill.json

echo "== analysis ($(date +%H:%M))"
python3 scripts/analyze_moe_distill.py | tee "$LOGS/moe_distill_analysis.txt"
