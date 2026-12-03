#!/usr/bin/env bash
# GPU checks before the step-1 run (plan: lab notebook 2026-11-23 20:00, "Validation on the GPU"; plan update 2026-11-24;
# fixes from the independent review of 2026-11-24). Every check can fail, every check runs even if an earlier one fails,
# and a check passes only if the runs it reads finished: exit status 0 and the last step logged. About 15 min.
#   V1  eval_heldout.py on 8 held-out SFT conversations: GPU and CPU agree within 1e-4 nats/token for both teachers, on
#       the same token counts, with the GPU run on cuda and the CPU run on cpu.
#   V2  MoE memory at the planned micro-batches, 20 micro-steps each, optimizer steps included (pretraining 8 x 16 at
#       length 340; SFT 4 x 4 at 512): in-process reserved peak below 5,800 MiB; nvidia-smi's card total is logged too.
#       If pretraining fails, the plan's fallback is 4 x 32 for both models, and V4 must then be redone at 4 x 32.
#   V3  the three distillation arms on the first 256 SFT lines at 16 x 8 (32 x 4 ran out of memory on 2026-11-24): the
#       cross-entropy of micro-steps 1-8 (all before the first
#       optimizer update) identical across arms, i.e. same student initialisation and same first batches; each arm's
#       reserved peak below 5,800 MiB.
#   V4  determinism under scripts/run_deterministic.py: two runs each of dense pretraining, MoE pretraining and the
#       MoE-teacher distillation arm give bit-identical final weights (scripts/compare_checkpoints.py).
#       Positive control: the same dense pretraining twice in PyTorch's default mode. If those differ, the test is shown
#       to detect nondeterminism; if identical, the summary says the test is not sensitive at this length.
# Usage (from MyModel/code):  bash scripts/gpu_checks.sh
set -euo pipefail
source "$(dirname "$0")/run_guard.sh" "$@"
cd "$(dirname "$0")/.."
CODE=$(pwd); ROOT=$(cd .. && pwd); LOGS=$ROOT/logs; MM=$CODE/third_party/minimind; PY=$ROOT/.venv/bin/python
REV=edba70ec15e06bc4280fbb96ac3383d73a7eab91
MOE_SHA=a050020ea6d1b9e824693d0db525b1a0a8b40f36a934ea8d89da161368f20cc1
DENSE_SHA=5b8c49f6c9d965092e651cafeeaeb8705558632b3fd4ac8ab319cbc5a3cbc4a0
OUT=$LOGS/gpu_checks_${RUN_ID}; mkdir -p "$OUT"
SUMMARY=$OUT/summary.txt; : > "$SUMMARY"
result() { echo "$1: $2 - $3" | tee -a "$SUMMARY"; }

echo "== setup: teachers, slices, and no stale check files"
if [ ! -f "$MM/out/full_sft_768_moe.pth" ]; then
  curl -fL -o "$MM/out/full_sft_768_moe.pth.part" \
    "https://huggingface.co/jingyaogong/minimind-3-pytorch/resolve/$REV/full_sft_768_moe.pth"
  mv "$MM/out/full_sft_768_moe.pth.part" "$MM/out/full_sft_768_moe.pth"
fi
echo "$MOE_SHA  $MM/out/full_sft_768_moe.pth" | sha256sum -c -
echo "$DENSE_SHA  $MM/out/full_sft_768.pth" | sha256sum -c -
# A crashed run must not leave an earlier run's checkpoint to be compared (review finding 2).
rm -f "$MM"/checkpoints/check_*_resume.pth "$MM"/checkpoints/check_*.pth "$MM"/out/check_*.pth
S=$MM/dataset/slices
head -n 160 "$S/pretrain_20k.jsonl" > "$S/check_pretrain_160.jsonl"    # 20 micro-steps at 8
head -n 80 "$S/sft_20k.jsonl" > "$S/check_sft_80.jsonl"                # 20 micro-steps at 4
head -n 256 "$S/sft_20k.jsonl" > "$S/check_sft_256.jsonl"              # 16 micro-steps at 16
sed -n '20001,20008p' "$MM/dataset/sft_t2t_mini.jsonl" > "$S/check_heldout_8.jsonl"

trainer() {  # tag, mode (det|default), script, args...: runs a MiniMind trainer; log and exit status in $OUT; never exits
  local tag=$1 mode=$2 script=$3 status=0; shift 3
  if [ "$mode" = det ]; then
    (cd "$MM/trainer" && "$PY" -u "$CODE/scripts/run_deterministic.py" "$script" "$@") > "$OUT/$tag.log" 2>&1 || status=$?
  else
    (cd "$MM/trainer" && "$PY" -u "$script" "$@") > "$OUT/$tag.log" 2>&1 || status=$?
  fi
  echo "$status" > "$OUT/$tag.status"
  echo "  $tag done, exit $status ($(date +%H:%M:%S))"
}
finished() {  # tag, steps: exit 0 and the last step "(N/N)" logged
  [ "$(cat "$OUT/$1.status" 2>/dev/null)" = 0 ] && grep -q "($2/$2)" "$OUT/$1.log"
}
peak() { grep -o 'reserved=[0-9]*' "$OUT/$1.log" | tail -1 | cut -d= -f2 || true; }
memory_verdict() {  # label, tag, steps
  local p; p=$(peak "$2")
  if ! finished "$2" "$3"; then result "$1" FAIL "run did not finish (exit $(cat "$OUT/$2.status"), see $OUT/$2.log)"
  elif [ -n "$p" ] && [ "$p" -lt 5800 ]; then result "$1" PASS "reserved peak $p MiB"
  else result "$1" FAIL "reserved peak ${p:-missing} MiB"; fi
}

echo "== V1 GPU vs CPU evaluation"
EV=(--data dataset/slices/check_heldout_8.jsonl --kind sft --max_length 340 --run_id "$RUN_ID"
    --model teacher_moe=768x8moe:out/full_sft_768_moe.pth --model teacher_dense=768x8:out/full_sft_768.pth)
"$PY" scripts/eval_heldout.py "${EV[@]}" --out "logs/gpu_checks_${RUN_ID}/v1_gpu.json" > "$OUT/v1_gpu.log" 2>&1 || true
CUDA_VISIBLE_DEVICES="" "$PY" scripts/eval_heldout.py "${EV[@]}" --allow_cpu --out "logs/gpu_checks_${RUN_ID}/v1_cpu.json" \
  > "$OUT/v1_cpu.log" 2>&1 || true
v1=$("$PY" - "$OUT" <<'EOF'
import json, sys
try:
    g, c = (json.load(open(f"{sys.argv[1]}/v1_{d}.json")) for d in ("gpu", "cpu"))
    assert g["provenance"]["device"] == "cuda" and c["provenance"]["device"] == "cpu", "devices are not cuda / cpu"
    gm, cm = g["models"], c["models"]
    assert set(gm) == set(cm) == {"teacher_moe", "teacher_dense"}, "model sets differ"
    assert all(gm[k]["tokens"] == cm[k]["tokens"] > 0 for k in gm), "token counts differ"
    diffs = {k: abs(gm[k]["ce_per_token"] - cm[k]["ce_per_token"]) for k in gm}
    ok = all(v < 1e-4 for v in diffs.values())  # False for NaN, unlike max()
    print(("PASS" if ok else "FAIL") + " - " + ", ".join(f"{k} |GPU-CPU| {v:.2e}" for k, v in diffs.items()))
except Exception as e:
    print(f"FAIL - could not compare: {e}")
EOF
)
result V1 "${v1%% - *}" "${v1#* - }"

echo "== V2 MoE memory"
nvidia-smi --query-gpu=timestamp,memory.used,memory.total --format=csv -l 1 > "$OUT/v2_nvidia_smi.csv" &
SMI=$!
trainer v2_moe_pretrain det train_pretrain.py --data_path ../dataset/slices/check_pretrain_160.jsonl --epochs 1 \
  --batch_size 8 --accumulation_steps 16 --log_interval 1 --save_interval 100000 --num_workers 2 --use_moe 1 \
  --save_weight check_v2_pre
trainer v2_moe_sft det train_full_sft.py --data_path ../dataset/slices/check_sft_80.jsonl --epochs 1 --from_weight none \
  --max_seq_len 512 --batch_size 4 --accumulation_steps 4 --log_interval 1 --save_interval 100000 --num_workers 2 \
  --use_moe 1 --save_weight check_v2_sft
kill "$SMI" 2>/dev/null || true
memory_verdict "V2 MoE pretraining 8 x 16" v2_moe_pretrain 20
memory_verdict "V2 MoE SFT 4 x 4" v2_moe_sft 20
card=$(tail -n +2 "$OUT/v2_nvidia_smi.csv" | cut -d, -f2 | grep -o '[0-9]*' | sort -n | tail -1 || true)
result "V2 card total (all processes, information only)" INFO "nvidia-smi memory.used peak ${card:-missing} MiB of 6,144"
if grep -q "V2 MoE pretraining 8 x 16: FAIL" "$SUMMARY"; then
  result "V2 fallback" INFO "pretraining must use 4 x 32 for both models; V4 below ran at 8 x 16 and must be redone at 4 x 32"
fi

echo "== V3 distillation arms: identical first micro-steps"
DIS=(--data_path ../dataset/slices/check_sft_256.jsonl --epochs 1 --batch_size 16 --accumulation_steps 8 \
  --learning_rate 5e-4 --warmup_ratio 0.0 --max_seq_len 340 --num_workers 2 --log_interval 1 --save_interval 100000 \
  --student_hidden_size 512 --student_num_layers 8 --student_use_moe 0 --from_student_weight none \
  --teacher_hidden_size 768 --teacher_num_layers 8 --from_teacher_weight full_sft --temperature 1.5)
trainer v3_moeT det train_distillation.py "${DIS[@]}" --teacher_use_moe 1 --alpha 0.5 --save_weight check_v3_moeT
trainer v3_denseT det train_distillation.py "${DIS[@]}" --teacher_use_moe 0 --alpha 0.5 --save_weight check_v3_denseT
trainer v3_noT det train_distillation.py "${DIS[@]}" --teacher_use_moe 0 --alpha 1.0 --save_weight check_v3_noT
early_ce() {  # the logged CE of micro-steps 1-8, before the first optimizer update
  grep -o '([1-8]/[0-9]*), loss: [^,]*, ce: [^,]*' "$OUT/$1.log" | sed 's/.*ce: //' | tr '\n' ' ' || true
}
a=$(early_ce v3_moeT); b=$(early_ce v3_denseT); c=$(early_ce v3_noT)
if ! { finished v3_moeT 16 && finished v3_denseT 16 && finished v3_noT 16; }; then
  result V3 FAIL "an arm did not finish (see $OUT/v3_*.log)"
elif [ "$(echo $a | wc -w)" -eq 8 ] && [ "$a" = "$b" ] && [ "$a" = "$c" ]; then
  result V3 PASS "CE of micro-steps 1-8 identical in all three arms: $a"
else result V3 FAIL "CE of micro-steps 1-8: moeT '$a', denseT '$b', noT '$c'"; fi
memory_verdict "V3 memory, MoE teacher" v3_moeT 16
memory_verdict "V3 memory, dense teacher" v3_denseT 16
memory_verdict "V3 memory, no teacher" v3_noT 16

echo "== V4 determinism, with a default-mode positive control"
PRE=(--data_path ../dataset/slices/check_pretrain_160.jsonl --epochs 1 --batch_size 8 --accumulation_steps 16 \
  --log_interval 1 --save_interval 100000 --num_workers 2)
trainer v4_dense_a det train_pretrain.py "${PRE[@]}" --use_moe 0 --save_weight check_v4_dense_a
trainer v4_dense_b det train_pretrain.py "${PRE[@]}" --use_moe 0 --save_weight check_v4_dense_b
trainer v4_moe_b det train_pretrain.py "${PRE[@]}" --use_moe 1 --save_weight check_v4_moe_b
trainer v4_moeT_b det train_distillation.py "${DIS[@]}" --teacher_use_moe 1 --alpha 0.5 --save_weight check_v4_moeT_b
trainer v4_default_a default train_pretrain.py "${PRE[@]}" --use_moe 0 --save_weight check_v4_default_a
trainer v4_default_b default train_pretrain.py "${PRE[@]}" --use_moe 0 --save_weight check_v4_default_b
C=$MM/checkpoints
cmp_pair() {  # label, tagA, tagB, steps, A, B, expect (identical|either)
  local out status=0
  if ! { finished "$2" "$4" && finished "$3" "$4"; }; then result "$1" FAIL "a run did not finish ($2, $3)"; return; fi
  out=$("$PY" scripts/compare_checkpoints.py "$5" "$6" 2>&1) || status=$?
  if [ $status -ge 2 ]; then result "$1" FAIL "$out"
  elif [ "$7" = identical ]; then
    if [ $status -eq 0 ]; then result "$1" PASS "$out"; else result "$1" FAIL "$out"; fi
  elif [ $status -eq 1 ]; then result "$1" SENSITIVE "default mode differs, so the test can detect drift: $out"
  else result "$1" "NOT SENSITIVE" "default mode was identical at this length; V4 shows repeatability only: $out"; fi
}
cmp_pair "V4 dense pretraining" v4_dense_a v4_dense_b 20 \
  "$C/check_v4_dense_a_768_resume.pth" "$C/check_v4_dense_b_768_resume.pth" identical
cmp_pair "V4 MoE pretraining" v2_moe_pretrain v4_moe_b 20 \
  "$C/check_v2_pre_768_moe_resume.pth" "$C/check_v4_moe_b_768_moe_resume.pth" identical
cmp_pair "V4 distillation (MoE teacher)" v3_moeT v4_moeT_b 16 \
  "$C/check_v3_moeT_512_resume.pth" "$C/check_v4_moeT_b_512_resume.pth" identical
cmp_pair "V4 positive control" v4_default_a v4_default_b 20 \
  "$C/check_v4_default_a_768_resume.pth" "$C/check_v4_default_b_768_resume.pth" either

echo; echo "== summary ($SUMMARY)"; cat "$SUMMARY"
if grep -q ": FAIL" "$SUMMARY"; then echo "SOME CHECKS FAILED"; exit 1; fi
echo "all checks passed"
