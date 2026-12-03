#!/usr/bin/env bash
# lm_eval.sh: one checkpoint's validation loss and perplexity on the pretraining hold-out (1% of FineWeb-Edu, the
# lines pretraining validates on): the metrics reference's "Perplexity (val set)" after SFT and after GSPO, and its
# check for catastrophic forgetting ("follows instructions but loses general knowledge"): the same loss at the end of
# pretraining (B3), after SFT (B4) and after GSPO (B5). One validation pass (--skip-train); no weights change.
# Required: LM_EVAL_CKPT, a checkpoint directory (pretraining, SFT or GSPO: the same model). Optional: LM_EVAL_ITERS,
# batches of 512 x 4,096 tokens (default 12: about the whole 26M-token hold-out once).
set -euo pipefail
: "${LM_EVAL_CKPT:?the checkpoint to evaluate}"
source "$(dirname "$0")/common.sh"

# The pretraining arrays (the same model, data and batch, so the number compares with pretraining's own validation
# loss); the weights only, and no training. The validation line ("validation loss at iteration 0 | lm loss value:
# ... | lm loss PPL: ...") is the result; code/scripts/run_report.py reads it.
launch "${PAR[@]}" "${MODEL[@]}" "${MOE_BASE[@]}" "${ROUTER_MAIN[@]}" "${DATA[@]}" "${OPT[@]}" "${LOG[@]}" \
       --eval-interval 100 --eval-iters "${LM_EVAL_ITERS:-12}" --skip-train \
       --load "$LM_EVAL_CKPT" --finetune --no-load-optim --no-load-rng "${MUST_LOAD[@]}" "${WANDB[@]}" "${EXTRA[@]}"
