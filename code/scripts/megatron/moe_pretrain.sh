#!/usr/bin/env bash
# moe_pretrain.sh: the main pretraining run (spec section 1.4). The router of MAIN_ROUTER (common.sh; v4 by
# default, spec section 7's decision), all 2.60B tokens, checkpoints every
# 200 steps with the 7.25 h safety net, the profiler on steps 50-53.
set -euo pipefail
source "$(dirname "$0")/common.sh"
launch "${PAR[@]}" "${MODEL[@]}" "${MOE_BASE[@]}" "${ROUTER_MAIN[@]}" "${DATA[@]}" "${OPT[@]}" "${RECOMPUTE[@]}" \
       "${LOG[@]}" "${EVAL[@]}" "${LOG_MOE[@]}" "${CKPT[@]}" "${PROF[@]}" "${WANDB[@]}" "${EXTRA[@]}"
