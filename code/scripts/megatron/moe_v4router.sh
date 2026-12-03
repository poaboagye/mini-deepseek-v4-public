#!/usr/bin/env bash
# moe_v4router.sh: balancing-study arm (spec section 1.3). The V4 router for 40 iterations, with the expert counts
# kept (STUDY_SAVE) and no checkpoint resumed.
set -euo pipefail
source "$(dirname "$0")/common.sh"
launch "${PAR[@]}" "${MODEL[@]}" "${MOE_BASE[@]}" "${ROUTER_V4[@]}" "${DATA[@]}" "${OPT[@]}" "${RECOMPUTE[@]}" \
       "${LOG[@]}" "${EVAL[@]}" "${STUDY_LOG_MOE[@]}" "${STUDY_SAVE[@]}" --exit-interval 40 "${WANDB[@]}" "${EXTRA[@]}"
