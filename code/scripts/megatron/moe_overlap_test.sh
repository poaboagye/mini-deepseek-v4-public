#!/usr/bin/env bash
# moe_overlap_test.sh: balancing-study arm (spec section 1.3). The V4 arm with expert-parallel communication
# overlapped with computation. Full recomputation blocks the overlap (handbook), so this arm uses selective
# recomputation, at 5-10 GB more memory. Keep the overlap flags for the main run only if this arm is faster AND fits.
set -euo pipefail
source "$(dirname "$0")/common.sh"
launch "${PAR[@]}" "${MODEL[@]}" "${MOE_BASE[@]}" "${ROUTER_V4[@]}" "${DATA[@]}" "${OPT[@]}" \
       --recompute-granularity selective --overlap-moe-expert-parallel-comm --delay-wgrad-compute \
       "${LOG[@]}" "${EVAL[@]}" "${STUDY_LOG_MOE[@]}" "${STUDY_SAVE[@]}" --exit-interval 40 "${PROF_ARM[@]}" "${WANDB[@]}" "${EXTRA[@]}"
