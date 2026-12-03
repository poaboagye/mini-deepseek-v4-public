#!/usr/bin/env bash
# serve_bench.sh: the serving benchmark of the final model (spec section 3.14), with Megatron's own inference examples
# at d6316eb45. Greedy (--top_k 1), bf16 weights and KV cache, and every answer exactly SERVE_TOKENS long
# (--termination-id -1 turns EOS off: text_generation_controller.py), so the runs are comparable. The prompts are a
# fixed file from code/scripts/make_serving_prompts.py (GSM8K test questions in the evaluation's order).
#
#   SERVE_MODE=concurrent  All 8 GPUs, expert parallel 8: examples/inference/offline_inference.py --use-coordinator
#                          (with expert parallelism the engine needs the coordinator:
#                          megatron/core/inference/apis/_llm_base.py). SERVE_REQUESTS prompts are submitted at once
#                          (default 512, one GSPO step's 64 x 8).
#   SERVE_MODE=batch1      One GPU, expert parallel 1 (the whole model is ~14 GB in bf16):
#                          examples/inference/advanced/gpt_dynamic_inference.py, one request at a time (one prompt per
#                          batch, drained between batches), two passes: the first is the warm-up.
#
# Results: $RUN_DIR/serve_<mode>.json, per request ttft and latency (s) and the tokens, plus the throughput, summarised
# by code/scripts/serving_report.py (TTFT, TPOT = (latency - ttft) / (tokens - 1), tokens/s). At start the engine logs
# its KV-cache summary (block size, pool size, usable blocks): set it beside the computed 16 KiB per token in bf16
# (16 layers x K and V x 4 KV heads x 64 dims x 2 bytes; megatron/core/inference/contexts/dynamic_context.py).
# Eager mode, as the RL rollouts ran. The CUDA-graph variant is not tested with expert parallelism here.
set -euo pipefail
: "${SERVE_CKPT:?the model to serve (the GSPO checkpoint)}" "${SERVE_PROMPTS:?the prompt file}"
: "${SERVE_MODE:?concurrent or batch1}"
source "$(dirname "$0")/common.sh"

SERVE_TOKENS=${SERVE_TOKENS:-256}
TOKENIZER_HF=(--tokenizer-type HuggingFaceTokenizer --tokenizer-model "$TOKENIZER_DIR")
SERVE=(--bf16 --load "$SERVE_CKPT" "${MUST_LOAD[@]}" --micro-batch-size 1
       --prompt-file "$SERVE_PROMPTS" --incoming-requests-per-sec -1 --output-every-n-results 1
       --num-tokens-to-generate "$SERVE_TOKENS" --termination-id -1 --top_k 1
       --inference-dynamic-batching-buffer-size-gb 20
       --inference-dynamic-batching-max-requests 512 --inference-dynamic-batching-max-tokens 16384)
# The dynamic engine's own limits (inference_config.py L363-364), as for the RL rollouts (rl_common.sh): without
# them it admits as many requests as the KV buffer has blocks, and on the rehearsal's shrunk model that came to
# 81,916 > its token budget, so both modes stopped at engine start (2026-11-26). 512 holds the concurrent mode's
# requests at once; the batch capacity the metrics reference asks for is the KV-limited one, from the engine's KV
# summary in the log (serving_report.py).

case "$SERVE_MODE" in
concurrent)
    LAUNCH_ENTRY="$MEGATRON_PATH/examples/inference/offline_inference.py"
    launch "${PAR[@]}" "${MODEL[@]}" "${MOE_BASE[@]}" "${ROUTER_MAIN[@]}" "${TOKENIZER_HF[@]}" "${SERVE[@]}" \
           --prompt-file-num-truncate "${SERVE_REQUESTS:-512}" --use-coordinator \
           --output-path "$RUN_DIR/serve_concurrent.json" "${EXTRA[@]}"
    ;;
batch1)
    LAUNCH_ENTRY="$MEGATRON_PATH/examples/inference/advanced/gpt_dynamic_inference.py"
    NPROC=1
    K=${SERVE_REQUESTS:-16}
    PAR1=()  # PAR with expert parallel 1: the checkpoint (saved at 8) is resharded on load (torch_dist)
    for ((i = 0; i < ${#PAR[@]}; i++)); do
        if [ "${PAR[i]}" = --expert-model-parallel-size ]; then PAR1+=("${PAR[i]}" 1); i=$((i + 1)); else PAR1+=("${PAR[i]}"); fi
    done
    launch "${PAR1[@]}" "${MODEL[@]}" "${MOE_BASE[@]}" "${ROUTER_MAIN[@]}" "${TOKENIZER_HF[@]}" "${SERVE[@]}" \
           --prompt-file-num-truncate "$K" --drain-between-batches --batch-boundaries "$(seq -s, 0 $((K - 1)))" \
           --inference-repeat-n 2 --output-path "$RUN_DIR/serve_batch1.json" "${EXTRA[@]}"
    ;;
*)
    echo "SERVE_MODE must be concurrent or batch1" >&2
    exit 1
    ;;
esac
