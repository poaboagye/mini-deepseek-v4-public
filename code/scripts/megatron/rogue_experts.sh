#!/usr/bin/env bash
# rogue_experts.sh: one iteration on one micro-batch per GPU from a checkpoint, with Megatron's activation dump, for
# the metrics reference's "Rogue experts: output norm >> layer median" (and its conditional profiling: "MaxVio spikes
# above 2 -> --save-activations-interval"). Megatron saves the inputs and outputs of every linear layer for each
# expert-parallel rank's last micro-batch (activation_logging.py; checkpointing.py save_grads) under
# $RUN_DIR/save/activations/iter_0000001/, and the gist's expert_watch.py turns them into per-expert output norms.
# At micro-batch 1 a dump is about 10 GB per GPU at full size, so this runs once (RUNBOOK B3), is read, and deleted.
# Required: ROGUE_CKPT, a checkpoint directory. Its weights are loaded only, and the one update is thrown away (a
# weights-only save to $RUN_DIR/save, deleted after the reading). No recomputation: one micro-batch fits.
set -euo pipefail
: "${ROGUE_CKPT:?the checkpoint whose experts to inspect}"
source "$(dirname "$0")/common.sh"

launch "${PAR[@]}" "${MODEL[@]}" "${MOE_BASE[@]}" "${ROUTER_MAIN[@]}" "${DATA[@]}" "${OPT[@]}" "${LOG[@]}" \
       --load "$ROGUE_CKPT" --finetune --no-load-optim --no-load-rng "${MUST_LOAD[@]}" \
       --save "$RUN_DIR/save" --save-interval 100000 --no-save-optim --no-save-rng \
       --save-activations-interval 1 --exit-interval 1 --eval-interval 100000 --eval-iters 1 \
       --micro-batch-size 1 --global-batch-size 8 "${WANDB[@]}" "${EXTRA[@]}"
