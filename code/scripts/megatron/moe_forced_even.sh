#!/usr/bin/env bash
# moe_forced_even.sh: balancing-study arm (spec section 1.3). The V4 arrays with forced even load balancing: the
# throughput ceiling (perfect balance) against which the routers are measured.
set -euo pipefail
source "$(dirname "$0")/common.sh"
launch "${PAR[@]}" "${MODEL[@]}" "${MOE_BASE[@]}" "${ROUTER_V4[@]}" --moe-router-force-load-balancing \
       "${DATA[@]}" "${OPT[@]}" "${RECOMPUTE[@]}" "${LOG[@]}" "${EVAL[@]}" "${STUDY_LOG_MOE[@]}" "${STUDY_SAVE[@]}" --exit-interval 40 \
       "${PROF_ARM[@]}" "${WANDB[@]}" "${EXTRA[@]}"
