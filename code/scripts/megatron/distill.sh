#!/usr/bin/env bash
# distill.sh: the dense-student distillation (spec section 5, decision 10), with NVIDIA Model Optimizer
# (nvidia-modelopt 0.48.0, installed only for B6). A 314M dense student (12 layers, hidden 1024, FFN 4,096, the
# teacher's attention style) trains from scratch on FineWeb-Edu twice, with the same initial weights, the same data
# order and the same number of steps:
#
#   DISTILL_ARM=ce   cross-entropy only: the control.
#   DISTILL_ARM=kd   CE + KL(teacher || student) on the logits at T = 1, against the frozen pretrained MoE
#                    (TEACHER_CKPT). ModelOpt computes 0.5 * (CE + KL) (modelopt/distill_alpha05.yaml); with the
#                    clip threshold halved, Adam then follows CE + KL with the control's clipping.
#
# DISTILL_STAGE=eval measures, on the same validation batches: a trained student (DISTILL_ARM=ce|kd) with the
# teacher attached ("lm loss" = CE at T = 1, "logits distillation loss" = KL(teacher || student)), or the teacher
# itself (DISTILL_ARM=teacher). Every run here goes through ModelOpt's layer spec (--modelopt-enabled where there is
# no teacher), so the teacher is the only difference between the arms. ModelOpt distillation refuses --manual-gc.
set -euo pipefail
: "${DISTILL_DIR:?where the students go}" "${DISTILL_ARM:?ce, kd or teacher}"
source "$(dirname "$0")/common.sh"
HERE="$(cd "$(dirname "$0")" && pwd)"
STAGE=${DISTILL_STAGE:-train}

# The student: the tested model arrays with four values replaced (no flag given twice). 16 heads of 64 dims with
# 4 key-value groups, RoPE, RMSNorm, QK layer norm and SwiGLU, as in the teacher. 314M parameters, 131M of them the
# tied embedding.
declare -A STUDENT_SIZE=([--num-layers]=12 [--hidden-size]=1024 [--ffn-hidden-size]=4096 [--num-attention-heads]=16)
MODEL_STUDENT=()
replaced=0
for ((i = 0; i < ${#MODEL[@]}; i++)); do
    flag=${MODEL[i]}
    if [ -n "${STUDENT_SIZE[$flag]+set}" ]; then
        MODEL_STUDENT+=("$flag" "${STUDENT_SIZE[$flag]}"); i=$((i + 1)); replaced=$((replaced + 1))
    else
        MODEL_STUDENT+=("$flag")
    fi
done
[ "$replaced" -eq "${#STUDENT_SIZE[@]}" ] || { echo "distill.sh: MODEL lacks a student size flag" >&2; exit 1; }
PAR_DENSE=(--tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1
           --expert-model-parallel-size 1)

# 400 steps of 256 rows x 4,096 tokens = 420M tokens. A short run: peak rate 1e-3, 10% warm-up, the last 20% WSD
# decay to 0 (decision 2's shape). Micro-batch 2: the teacher arm's loss holds full-vocabulary fp32 logits.
DISTILL_STEPS=${DISTILL_STEPS:-400}
DISTILL_SAMPLES=$((DISTILL_STEPS * 256))
if [ "$DISTILL_ARM" = kd ]; then CLIP=0.5; else CLIP=1; fi
DISTILL_OPT=(--use-distributed-optimizer --overlap-grad-reduce --overlap-param-gather
             --micro-batch-size "${DISTILL_MICRO_BATCH:-2}" --global-batch-size 256 --train-samples "$DISTILL_SAMPLES"
             --optimizer adam --adam-beta1 0.9 --adam-beta2 0.95 --clip-grad "$CLIP" --weight-decay 0.1
             --lr 1e-3 --min-lr 0 --lr-warmup-samples $((DISTILL_SAMPLES / 10)) --lr-decay-samples "$DISTILL_SAMPLES"
             --lr-decay-style WSD --lr-wsd-decay-style linear --lr-wsd-decay-samples $((DISTILL_SAMPLES / 5))
             --cross-entropy-loss-fusion --cross-entropy-fusion-impl native --enable-experimental --bf16)

# TEACHER_CKPT: the pretrained MoE checkpoint (decision 10: the base, not GSPO), for every stage but train:ce.
# TEACHER_CONFIG: the teacher's architecture (the rehearsal uses its shrunk model: modelopt/teacher_moe_rehearsal.yaml).
TEACHER=(--export-kd-teacher-load "${TEACHER_CKPT:-}"
         --export-kd-teacher-model-config "${TEACHER_CONFIG:-$HERE/modelopt/teacher_moe.yaml}"
         --export-kd-cfg "$HERE/modelopt/distill_alpha05.yaml")

case "$STAGE:$DISTILL_ARM" in
train:ce | train:kd)
    if [ "$DISTILL_ARM" = kd ]; then : "${TEACHER_CKPT:?}"; KD=("${TEACHER[@]}"); else KD=(--modelopt-enabled); fi
    launch "${PAR_DENSE[@]}" "${MODEL_STUDENT[@]}" "${DATA[@]}" "${DISTILL_OPT[@]}" "${LOG_NO_GC[@]}" "${EVAL[@]}" \
           --export-te-mcore-model "${KD[@]}" \
           --save "$DISTILL_DIR/$DISTILL_ARM" --save-interval 100000 --no-save-optim --no-save-rng \
           --exit-duration-in-mins "${EXIT_MINS:-25}" "${WANDB[@]}" "${EXTRA[@]}"
    ;;
eval:ce | eval:kd)
    : "${TEACHER_CKPT:?}"
    launch "${PAR_DENSE[@]}" "${MODEL_STUDENT[@]}" "${DATA[@]}" "${DISTILL_OPT[@]}" "${LOG_NO_GC[@]}" "${EVAL[@]}" \
           --export-te-mcore-model "${TEACHER[@]}" \
           --load "$DISTILL_DIR/$DISTILL_ARM" --finetune --skip-train "${MUST_LOAD[@]}" "${EXTRA[@]}"
    ;;
eval:teacher)
    # The teacher alone, as trained (the MoE arrays, expert parallel 8), on the same validation batches: the
    # validation set's size and order follow the training samples, batch and evaluation settings, which match.
    : "${TEACHER_CKPT:?}"
    launch "${PAR[@]}" "${MODEL[@]}" "${MOE_SEQ[@]}" "${ROUTER_MAIN[@]}" "${DATA[@]}" "${DISTILL_OPT[@]}" \
           "${LOG_NO_GC[@]}" "${EVAL[@]}" --export-te-mcore-model --modelopt-enabled \
           --load "$TEACHER_CKPT" --finetune --skip-train "${MUST_LOAD[@]}" "${EXTRA[@]}"
    ;;
*)
    echo "DISTILL_STAGE:DISTILL_ARM must be train:ce, train:kd, eval:ce, eval:kd or eval:teacher" >&2
    exit 1
    ;;
esac
