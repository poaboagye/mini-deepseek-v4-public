#!/usr/bin/env bash
# moe_aux.sh: balancing-study arm (spec section 1.3). The handbook's tested aux-loss router in place of V4's; the
# model, data, optimizer and seed are the same as moe_v4router.sh, so only the router differs.
set -euo pipefail
source "$(dirname "$0")/common.sh"
launch "${PAR[@]}" "${MODEL[@]}" "${MOE_BASE[@]}" "${ROUTER_AUX[@]}" "${DATA[@]}" "${OPT[@]}" "${RECOMPUTE[@]}" \
       "${LOG[@]}" "${EVAL[@]}" "${STUDY_LOG_MOE[@]}" "${STUDY_SAVE[@]}" --exit-interval 40 "${PROF_ARM[@]}" "${WANDB[@]}" "${EXTRA[@]}"
