#!/usr/bin/env bash
# moe_nvlink_off.sh: balancing-study arm (spec section 1.3). The V4 arm with NCCL peer-to-peer turned off, so the
# all-to-all leaves NVLink: the communication-cost lesson. P2P only, as in the plan of record: turning off shared
# memory as well would force the network path, which on a pod without InfiniBand is TCP sockets. NCCL_DEBUG=INFO
# records which transport NCCL chose. Capped at 10 minutes even if it has not reached 40 iterations.
set -euo pipefail
export NCCL_P2P_DISABLE=1 NCCL_DEBUG=INFO
source "$(dirname "$0")/common.sh"
launch "${PAR[@]}" "${MODEL[@]}" "${MOE_BASE[@]}" "${ROUTER_V4[@]}" "${DATA[@]}" "${OPT[@]}" "${RECOMPUTE[@]}" \
       "${LOG[@]}" "${EVAL[@]}" "${STUDY_LOG_MOE[@]}" "${STUDY_SAVE[@]}" --exit-interval 40 --exit-duration-in-mins 10 \
       "${PROF_ARM[@]}" "${WANDB[@]}" "${EXTRA[@]}"
