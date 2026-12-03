#!/usr/bin/env bash
# moe_v4_qb.sh: balancing-study arm added on 2026-11-26 (spec section 7's router decision): V4's sqrtsoftplus scores
# and routed scaling with quantile balancing in place of the sign-rule expert bias. Quantile balancing solves each
# expert's bias from the global batch's score quantiles instead of stepping it by a fixed rate; from initialization the
# handbook measured it fastest of five routers (139 TFLOP/s against the sign rule's 99 at 1e-3, iterations 100-120,
# L724-729). Megatron refuses any aux loss beside it, so V4's sequence-wise loss is off; the model, data, optimizer and
# seed are the same as moe_v4router.sh, so only the balancing differs.
set -euo pipefail
source "$(dirname "$0")/common.sh"
ROUTER_V4_QB=(--moe-router-score-function sqrtsoftplus --moe-router-load-balancing-type quantile_balancing
              --moe-aux-loss-coeff 0 --moe-router-topk-scaling-factor 2.5)
launch "${PAR[@]}" "${MODEL[@]}" "${MOE_BASE[@]}" "${ROUTER_V4_QB[@]}" "${DATA[@]}" "${OPT[@]}" "${RECOMPUTE[@]}" \
       "${LOG[@]}" "${EVAL[@]}" "${STUDY_LOG_MOE[@]}" "${STUDY_SAVE[@]}" --exit-interval 40 "${WANDB[@]}" "${EXTRA[@]}"
