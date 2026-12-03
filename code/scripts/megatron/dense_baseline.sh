#!/usr/bin/env bash
# dense_baseline.sh: the dense reference (spec section 1.3), as in the handbook's tested dense run: the same model
# with a dense 8,192-wide FFN in place of the experts, no expert parallelism, 120 iterations. No experts means no
# expert counts, so no --save and no checkpoint.
set -euo pipefail
source "$(dirname "$0")/common.sh"
PAR_DENSE=(--tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1
           --expert-model-parallel-size 1)
launch "${PAR_DENSE[@]}" "${MODEL[@]}" "${DATA[@]}" "${OPT[@]}" "${RECOMPUTE[@]}" "${LOG[@]}" "${EVAL[@]}" \
       --exit-interval 120 "${WANDB[@]}" "${EXTRA[@]}"
