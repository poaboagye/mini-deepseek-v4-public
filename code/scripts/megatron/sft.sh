#!/usr/bin/env bash
# sft.sh: supervised fine-tuning from the final pretraining checkpoint (spec section 2.3; decision 19).
# The data, optimizer and validation arrays are in sft_common.sh (shared with the QAD stage of qat_4bit.sh). The
# handbook did not run SFT, so beyond the tested model and optimizer arrays these flags follow Megatron's own SFT
# path at d6316eb45 (with our patch for the identity format's pad token).
set -euo pipefail
: "${PRETRAIN_CKPT:?}" "${SFT_DIR:?}"
source "$(dirname "$0")/common.sh"
source "$(dirname "$0")/sft_common.sh"

# Expert counts every 26 steps: 26, 52, 78 and 104, SFT's last step (at 35 they stopped at 70).
# Weights from the pretraining checkpoint only (--finetune: iteration 0, a fresh optimizer). Weights-only saves at
# about each epoch (every 35 steps), so the epoch with the lowest validation loss can start GSPO.
SFT_CKPT=(--finetune --load "$PRETRAIN_CKPT" "${MUST_LOAD[@]}" --save "${CKPT_DIR:-$RUN_DIR/ckpt}" --save-interval 35
          --no-save-optim --no-save-rng --exit-duration-in-mins "${EXIT_MINS:-30}")

launch "${PAR[@]}" "${MODEL[@]}" "${MOE_BASE[@]}" "${ROUTER_MAIN[@]}" "${SFT_DATA[@]}" "${SFT_OPT[@]}" \
       "${RECOMPUTE[@]}" "${LOG[@]}" "${SFT_EVAL[@]}" --save-tokens-per-expert-interval 26 "${SFT_CKPT[@]}" \
       "${WANDB[@]}" "${EXTRA[@]}"
