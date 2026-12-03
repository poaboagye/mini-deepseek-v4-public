#!/usr/bin/env bash
# eval.sh: the held-out evaluations of the evaluation plan (spec section 3.8, decision E), in Megatron's RL
# inference-only mode (--skip-train --perform-rl-step; training.py L2149-2233). No training and no saving.
#   before SFT  (the pretrained model): EVAL_CONFIG=code/rl/curriculum_env.yaml   (greedy; pass@1-8 on GSM8K's
#                                        first 50, the in-run evaluation's gsm8k_pass8)
#   after SFT, after GSPO:              EVAL_CONFIG=code/rl/heldout_eval_env.yaml (greedy + pass@1-8)
# EVAL_PROMPTS is the number of prompts per set, in each agent's fixed hash order: 200 = the subset (all 180 of
# MultiArith); 5000 = every set in full (MATH scored on 4,981, decision 11a). eval_budget.py runs the subset first,
# then the full sets that fit the budget.
# In this mode Megatron logs each set's means to the log, TensorBoard and W&B (eval_only/*, rl_utils.py L2878-2898);
# every problem's result also goes to EVAL_RESULTS (JSONL).
# Required: EVAL_CKPT (the checkpoint to evaluate), CURRICULUM_DIR, EVAL_CONFIG, EVAL_PROMPTS.
set -euo pipefail
: "${EVAL_CKPT:?}" "${EVAL_CONFIG:?}" "${EVAL_PROMPTS:?200 = the subset; 5000 = the full sets}"
source "$(dirname "$0")/common.sh"
source "$(dirname "$0")/rl_common.sh"
export EVAL_RESULTS="${EVAL_RESULTS:-$RUN_DIR/eval_results.jsonl}"
# The inference-only mode also collects one curriculum batch (64 prompts x 8) before evaluating: keep its answers and
# its step summary (solve rate, mixed groups: the gate's group-signal check, spec 3.6) in files, not only the log.
export RL_ROLLOUT_LOG="${RL_ROLLOUT_LOG:-$RUN_DIR/rollouts.jsonl}" RL_STEP_STATS="${RL_STEP_STATS:-$RUN_DIR/step_stats.jsonl}" \
       RL_ROLLOUT_LOGPROBS="${RL_ROLLOUT_LOGPROBS:-$RUN_DIR/rollout_logprobs.jsonl}"

EVAL=("${RL_COMMON[@]}" --skip-train --langrl-env-config "$EVAL_CONFIG" --rl-prompts-per-eval "$EVAL_PROMPTS"
      --grpo-group-size 8 --grpo-prompts-per-step "${EVAL_COLLECT_PROMPTS:-64}"  # the control run: 16 (its long answers)
      --micro-batch-size 1 --global-batch-size 128 --train-samples 512 --bf16
      --lr 0  # no update is made, but Megatron builds the LR scheduler anyway: float(None) without it (L148)
      --pretrained-checkpoint "$EVAL_CKPT" --finetune --load "$EVAL_CKPT" "${MUST_LOAD[@]}")
# EVAL_CKPT_STEP: a saved iteration other than the latest (e.g. each SFT epoch, RUNBOOK B4)
[ -n "${EVAL_CKPT_STEP:-}" ] && EVAL+=(--ckpt-step "$EVAL_CKPT_STEP")

# No --log-max-attention-logit here: the inference-only mode runs Megatron's training loop without a training forward,
# so the logit is None, and training_log's add_scalar fails on it (training.py L3850) after the curriculum batch
# (rehearsal, 2026-11-26).
LOG_EVAL=()
for flag in "${LOG_RL[@]}"; do
    [ "$flag" = --log-max-attention-logit ] || LOG_EVAL+=("$flag")
done

# EVAL_MODELOPT=1 (a ModelOpt 4-bit checkpoint) is refused. The checkpoint loads (our patch detects ModelOpt before the
# model config is built), but ModelOpt's attention wrapper raises in flash_decode_and_prefill, the only attention path
# of the dynamic engine Megatron's RL loop uses (attention.py L1645-1650; modelopt quantization/plugins/megatron.py
# L461-464), and the run then hangs (rehearsal row 8, 2026-11-26). The 4-bit models are judged by qat_4bit.sh's
# evaluation (held-out loss and KL to bf16; the decision).
if [ "${EVAL_MODELOPT:-0}" = 1 ]; then
    echo "eval.sh: EVAL_MODELOPT=1 is not supported: ModelOpt's attention cannot run in Megatron's dynamic inference" \
         "engine. Use qat_4bit.sh with QAT_STAGE=eval." >&2
    exit 2
fi
MOE_EVAL=("${MOE_BASE[@]}")

launch_rl "${PAR[@]}" "${MODEL_RL[@]}" "${MOE_EVAL[@]}" "${ROUTER_MAIN[@]}" "${TOKENIZER[@]}" "${EVAL[@]}" \
          "${LOG_EVAL[@]}" "${WANDB[@]}" "${EXTRA[@]}"
