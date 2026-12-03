#!/usr/bin/env bash
# qat_4bit.sh: 4-bit expert weights for the final GSPO model (spec section 4, decision 9), with NVIDIA Model Optimizer
# (nvidia-modelopt 0.48.0, installed only for this stage: RUNBOOK.md B6). One stage per run:
#
#   QAT_STAGE=ptq   Post-training quantization with Megatron's own examples/post_training/modelopt/quantize.py:
#                   W4A16, INT4 with one scale per block of 128, on the routed-expert weights only
#                   (modelopt/int4_experts_w4a16.yaml). Weights only, so no calibration data. This is the
#                   "plain 4-bit" model, and the start of QAD. Saved to $QAT_DIR/ptq.
#   QAT_STAGE=qad   Quantization-aware distillation: the 4-bit model trains with the quantize-dequantize forward
#                   and a straight-through backward, against the frozen bf16 GSPO model as teacher. ModelOpt's
#                   default loss: KL(teacher || student) on the logits at T = 1, with no cross-entropy term. On
#                   the SFT lines (prompt tokens masked). Not cross-entropy on the SFT answers: that would pull the
#                   GSPO model back toward the SFT model. Saved to $QAT_DIR/qad.
#   QAT_STAGE=eval  One validation pass (--skip-train) of QAT_MODEL=bf16|ptq|qad over the 46 SFT validation lines,
#                   with the bf16 GSPO model attached as teacher. The log's validation line gives the per-token
#                   loss ("lm loss") and KL(bf16 || model) ("logits distillation loss"). The bf16 model goes
#                   through the same ModelOpt layer spec, so only the weights differ (its KL should read 0).
#
# Megatron's ModelOpt layer spec builds the experts as SequentialMLP with plain linears
# (megatron/core/post_training/modelopt/gpt/model_specs.py). Their checkpoint keys are interchangeable with the
# grouped GEMM's (megatron/core/transformer/moe/experts.py, TEGroupedMLP.sharded_state_dict), and quantize.py turns
# --moe-grouped-gemm off; the QAD and evaluation runs leave it out too. --export-te-mcore-model remaps Transformer
# Engine's fused layer-norm keys on load and back on save. ModelOpt distillation refuses --manual-gc, hence LOG_NO_GC.
set -euo pipefail
: "${GSPO_CKPT:?the bf16 GSPO checkpoint}" "${SFT_DIR:?}" "${QAT_DIR:?where the 4-bit checkpoints go}"
: "${QAT_STAGE:?ptq, qad or eval}"
source "$(dirname "$0")/common.sh"
HERE="$(cd "$(dirname "$0")" && pwd)"

MODELOPT=(--export-te-mcore-model)  # MOE_SEQ (common.sh): MOE_BASE without the grouped GEMM

case "$QAT_STAGE" in
ptq)
    LAUNCH_ENTRY="$MEGATRON_PATH/examples/post_training/modelopt/quantize.py"
    # quantize.py builds its calibration loader even for --weight-only, which never runs a forward on it (L555-575),
    # and its default dataset (nvidia/Nemotron-Post-Training-Dataset-v2) is gated: the rehearsal's PTQ stopped there
    # (2026-11-26). ModelOpt 0.48 takes a local .jsonl with a "text" field (dataset_utils.py get_dataset_samples):
    # 64 training-curriculum questions (no test set), so the loader builds offline.
    CALIB="$QAT_DIR/calib.jsonl"
    [ "${DRY_RUN:-0}" = 1 ] || mkdir -p "$QAT_DIR"
    [ "${DRY_RUN:-0}" = 1 ] || python3 -c "import json, sys; rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()][:64]; open(sys.argv[2], 'w').write(''.join(json.dumps({'text': r['question']}) + '\n' for r in rows))" \
        "$CURRICULUM_DIR/easy.jsonl" "$CALIB"
    # quantize.sh's own defaults (--finetune --auto-detect-ckpt-format --export-te-mcore-model), our recipe, and
    # --weight-only: mtq.quantize without a data forward (quantize.py L601-602), which still sets every weight's
    # block scales (modelopt/torch/quantization/model_calib.py, weight_only_quantize). The post-quantization sample
    # generation is skipped: it would add a BOS our model never saw; the eval stage measures the model instead.
    launch "${PAR[@]}" "${MODEL[@]}" "${MOE_SEQ[@]}" "${ROUTER_MAIN_FROZEN[@]}" \
           --tokenizer-type HuggingFaceTokenizer --tokenizer-model "$TOKENIZER_DIR" \
           --bf16 --micro-batch-size 1 --distributed-timeout-minutes 30 \
           --load "$GSPO_CKPT" --finetune --auto-detect-ckpt-format "${MUST_LOAD[@]}" "${MODELOPT[@]}" \
           --recipe "$HERE/modelopt/int4_experts_w4a16.yaml" --weight-only --skip-generate \
           --calib-dataset-path-or-name "$CALIB" --calib-size 64 \
           --save "$QAT_DIR/ptq" --save-interval 100000 "${EXTRA[@]}"  # quantize.py saves once, at the end;
    # Megatron asks for an interval with --save (arguments.py L1321-1322), as its ModelOpt confs give it
    ;;
qad)
    SFT_SAMPLES=${QAD_SAMPLES:-2240}  # one epoch of the 2,210 SFT lines, in whole steps of 64 (35 steps)
    SFT_MICRO_BATCH=${QAD_MICRO_BATCH:-1}  # the teacher's loss holds full-vocabulary fp32 logits (sft_common.sh);
                                           # the rehearsal checks whether 2 fits (same vocabulary, same logits)
    source "$HERE/sft_common.sh"
    launch "${PAR[@]}" "${MODEL[@]}" "${MOE_SEQ[@]}" "${ROUTER_MAIN_FROZEN[@]}" "${SFT_DATA[@]}" "${SFT_OPT[@]}" \
           "${RECOMPUTE[@]}" "${LOG_NO_GC[@]}" "${SFT_EVAL[@]}" "${MODELOPT[@]}" \
           --load "$QAT_DIR/ptq" --finetune "${MUST_LOAD[@]}" --export-kd-teacher-load "$GSPO_CKPT" \
           --save "$QAT_DIR/qad" --save-interval 100000 --no-save-optim --no-save-rng \
           --exit-duration-in-mins "${EXIT_MINS:-15}" "${WANDB[@]}" "${EXTRA[@]}"
    ;;
eval)
    case "${QAT_MODEL:?bf16, ptq or qad}" in
        bf16) EVAL_LOAD=$GSPO_CKPT ;;
        ptq | qad) EVAL_LOAD=$QAT_DIR/$QAT_MODEL ;;
        *) echo "QAT_MODEL must be bf16, ptq or qad" >&2; exit 1 ;;
    esac
    SFT_SAMPLES=64 SFT_MICRO_BATCH=${QAD_MICRO_BATCH:-1}
    source "$HERE/sft_common.sh"
    # --skip-train runs one validation pass and builds no optimizer (megatron/training/training.py); the 64
    # training samples only satisfy the argument checks. No W&B: Megatron writes no metrics with --skip-train.
    launch "${PAR[@]}" "${MODEL[@]}" "${MOE_SEQ[@]}" "${ROUTER_MAIN_FROZEN[@]}" "${SFT_DATA[@]}" "${SFT_OPT[@]}" \
           "${LOG_NO_GC[@]}" --eval-interval 1 --eval-iters 1 "${MODELOPT[@]}" \
           --load "$EVAL_LOAD" --finetune --skip-train "${MUST_LOAD[@]}" --export-kd-teacher-load "$GSPO_CKPT" "${EXTRA[@]}"
    ;;
*)
    echo "QAT_STAGE must be ptq, qad or eval" >&2
    exit 1
    ;;
esac
