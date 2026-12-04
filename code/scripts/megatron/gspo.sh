#!/usr/bin/env bash
# gspo.sh: GSPO from the chosen SFT checkpoint (spec section 3) with Megatron's own RL loop (train_rl.py), our patch
# (code/patches/megatron-d6316eb45.patch: sequence-level ratios, the correctness filter, the identity pad fix, the
# agent's registration, the inference coordinator as a daemon process so a crashed run exits) and our curriculum agent
# (code/rl/megatron_agent.py, config code/rl/curriculum_env.yaml).
# Built from Megatron's RL example (examples/rl/README.md, model_configs/common.sh, nemotron6_3b_moe.sh) on top of
# the tested model arrays. The handbook did not run RL.
#
# Required: SFT_CKPT (the SFT checkpoint directory, its tracker set to the epoch with the lowest validation loss),
#           CURRICULUM_DIR (data/curriculum), GSPO_LR (the rate chosen by the calibration of spec section 3.13).
# The reference model: Megatron loads --pretrained-checkpoint (the SFT checkpoint) at start and keeps those weights
# as pi_ref for the whole run, also after a restart (training.py L4672-4705).
set -euo pipefail
: "${SFT_CKPT:?}" "${CURRICULUM_DIR:?}" "${GSPO_LR:?the learning rate, 1e-6 in our runs (see the RL guide)}"
source "$(dirname "$0")/common.sh"
source "$(dirname "$0")/rl_common.sh"
export CURRICULUM_STATE="${CURRICULUM_STATE:-$RUN_DIR/curriculum_state.json}"
# Our GSPO metrics (spec 3.7-3.10, 25): per-answer training stats per GPU (our patch's loss_func), every rollout and the
# per-step rollout summary (the agent). gspo_calibration_report.py reads the first for the rate calibration.
export RL_SEQ_STATS_DIR="${RL_SEQ_STATS_DIR:-$RUN_DIR/seq_stats}" RL_ROLLOUT_LOG="${RL_ROLLOUT_LOG:-$RUN_DIR/rollouts.jsonl}" \
       RL_ROLLOUT_LOGPROBS="${RL_ROLLOUT_LOGPROBS:-$RUN_DIR/rollout_logprobs.jsonl}"
export RL_STEP_STATS="${RL_STEP_STATS:-$RUN_DIR/step_stats.jsonl}"

PROMPTS_PER_STEP=${PROMPTS_PER_STEP:-64}   # proposed; the rehearsal's generation timing confirms it
GROUP_SIZE=${GROUP_SIZE:-8}                # G (spec 3.2)
# The 8 x H100 main run (decided 2026-11-26, after the SFT->RL gate's group signal failed: 1.6-6.3% of groups mixed at
# the easy tier against 30%, while pass@8 was 11-17% on the word-problem sets): PROMPTS_PER_STEP=16 GROUP_SIZE=32, the
# same 512 rollouts per step, and RL_ENV_CONFIG=code/rl/curriculum_env_medium.yaml (the medium tier, held fixed).
# Optimizer updates per rollout batch: 4 mini-batches (the main run). The control run (row 33): 1, PocketRL's one update
# per step of 16 prompts x 8 answers.
UPDATES_PER_STEP=${UPDATES_PER_STEP:-4}
GLOBAL_BATCH=$(( PROMPTS_PER_STEP * GROUP_SIZE / UPDATES_PER_STEP ))
# The curriculum agent counts its steps in rollouts: one GSPO step's, whatever PROMPTS_PER_STEP is (megatron_agent.py).
export RL_ROLLOUTS_PER_STEP=$(( PROMPTS_PER_STEP * GROUP_SIZE ))

# GSPO (spec 3.2, our patch): sequence-level ratios, clip 3e-4/4e-4, beta 0.01, the correctness filter. The in-run
# evaluation covers the dev split and the six held-out subsets, greedy (curriculum_env.yaml; decision E).
# GSPO_FILTER_BY_CORRECTNESS=0 is for the rehearsal's learning test only. The filter gives all-right and all-wrong
# groups advantage 0; the shrunk model solves nothing, so with it no update carries a signal, while without it the
# length penalty and the format bonus are one it can learn. Megatron has no --no-grpo-filter-groups-by-correctness,
# so the flag is left out. Saturday: on (the default).
if [ "${GSPO_FILTER_BY_CORRECTNESS:-1}" = 1 ]; then FILTER=(--grpo-filter-groups-by-correctness); else FILTER=(); fi
# The clip (GSPO paper: 3e-4 / 4e-4 on the sequence ratio). The 8 x H100 main run (decided 2026-11-26): the first
# update's ratio was not exactly 1 (median |log s| 4.9e-3 with no weight change: numerical noise between Megatron's
# no-grad log-prob pass and its training pass at expert parallelism 8, p99 0.034), 16x the paper's clip, so noise alone
# clipped 4-20% of answers per update; GSPO_CLIP_LOW=2e-2 GSPO_CLIP_HIGH=2.7e-2 sit just above that noise.
RL=("${RL_COMMON[@]}" --langrl-env-config "${RL_ENV_CONFIG:-$CODE_DIR/rl/curriculum_env.yaml}"
    --grpo-group-size "$GROUP_SIZE" --grpo-prompts-per-step "$PROMPTS_PER_STEP" --grpo-iterations 1
    --grpo-importance-sampling-level sequence "${FILTER[@]}"
    --grpo-clamp-eps-lower "${GSPO_CLIP_LOW:-3e-4}" --grpo-clamp-eps-upper "${GSPO_CLIP_HIGH:-4e-4}"
    --grpo-kl-beta 0.01 --grpo-entropy-term-weight 0.0
    --rl-prompts-per-eval "${RL_PROMPTS_PER_EVAL:-200}")  # the control run: 500, all of MATH-500

# The tested optimizer at the calibrated rate, constant after a 5-update warm-up (spec 3.13). Long enough for the
# window; the time cap ends the run.
# The learning rate warms up over 5 updates, and Megatron refuses a run that ends inside its warm-up.
if [ -n "${GSPO_SAMPLES:-}" ] && [ "$GSPO_SAMPLES" -le $(( 5 * GLOBAL_BATCH )) ]; then
    echo "gspo.sh: GSPO_SAMPLES=$GSPO_SAMPLES ends inside the 5-update warm-up; use at least $(( 6 * GLOBAL_BATCH ))" >&2
    exit 2
fi
GSPO_OPT=(--use-distributed-optimizer --overlap-grad-reduce --overlap-param-gather
          --micro-batch-size 1 --global-batch-size "$GLOBAL_BATCH" --train-samples "${GSPO_SAMPLES:-512000}"
          --optimizer adam --adam-beta1 0.9 --adam-beta2 0.95 --adam-eps 1e-8 --clip-grad 1 --weight-decay 0.1
          --lr "$GSPO_LR" --min-lr "$GSPO_LR" --lr-warmup-samples $(( 5 * GLOBAL_BATCH )) --lr-decay-style constant
          --calculate-per-token-loss --accumulate-allreduce-grads-in-fp32 --bf16)

# Megatron counts RL iterations in optimizer updates: one GSPO step (one rollout batch) is UPDATES_PER_STEP of them,
# and the intervals must be divisible by it (validate_args). So "every 50 GSPO steps" (spec 3.8, 3.11, 3.12) is 200
# in the main run, 50 in the control run.
PER_STEP=$UPDATES_PER_STEP
EVERY_50_STEPS=$(( 50 * PER_STEP ))

# Checkpoints with optimizer state (fp32 main weights inside it) every 50 GSPO steps, so a restart resumes exactly; the
# curriculum's state goes to CURRICULUM_STATE every step (the agent). The time cap ends the run.
# No --finetune: with --load empty, Megatron starts from --pretrained-checkpoint with finetune semantics by itself
# (iteration 0, a fresh optimizer: checkpointing.py, "attempting to finetune with checkpoint in"); with a checkpoint in
# --load, a restart then resumes its iteration, optimizer and RNG. With --finetune always on, the rehearsal's restart
# loaded the GSPO checkpoint "at iteration 0" without its optimizer and overwrote the tracker (2026-11-26).
GSPO_CKPT=(--pretrained-checkpoint "$SFT_CKPT" --save "${CKPT_DIR:-$RUN_DIR/ckpt}"
           --load "${CKPT_DIR:-$RUN_DIR/ckpt}" --save-interval "$EVERY_50_STEPS" --exit-duration-in-mins "${EXIT_MINS:-80}"
           "${MUST_LOAD[@]}")

# In-run evaluation every 50 GSPO steps, greedy: the dev split (the solve rate of spec section 7) and the six held-out
# subsets of 200 (decision E). The step-time breakdown (generation, update, sync) goes to TensorBoard and W&B.
GSPO_LOG=(--eval-interval "$EVERY_50_STEPS" --eval-iters 1 --timing-log-level 1 --log-timers-to-tensorboard)
if [ ${#MOE_BASE[@]} -gt 0 ]; then GSPO_LOG+=(--save-tokens-per-expert-interval "$PER_STEP"); fi  # MoE models only
# The expert counts every GSPO step (on its 4th update), so the routing-stability rule (MaxVio > 2x its value at the
# start of RL, spec 3.11) has a step-1 baseline; at every 50 steps the first value came at step 50. As in SFT, they
# count each token twice under full recomputation, and the RL training forward routes padding too (no padding mask):
# MaxVio, a ratio, is read relative to its own baseline, so both are constant factors.

# CALIBRATION=1: the rate calibration of spec section 3.13, one run per rate (GSPO_LR) in its own RUN_DIR. One GSPO
# step (one rollout batch, its 4 updates) from the SFT weights, then stop. Nothing is saved: Megatron would write a
# full checkpoint at the exit with --save, and the expert counts need --save, so both are off. No in-run evaluation.
if [ "${CALIBRATION:-0}" = 1 ]; then
    GSPO_CKPT=(--pretrained-checkpoint "$SFT_CKPT" --finetune --exit-interval "$PER_STEP" "${MUST_LOAD[@]}")
    GSPO_LOG=(--eval-interval 1000000 --eval-iters 1 --timing-log-level 1 --log-timers-to-tensorboard)
    # CALIBRATION_SAVE=1 (the rehearsal only): a weights-only save at the exit, so code/scripts/bf16_update_reach.py
    # can count how much of the step reached the bf16 weights every forward uses (spec section 23, item 6). Off on
    # Saturday: each save of the full model is about 14 GB.
    if [ "${CALIBRATION_SAVE:-0}" = 1 ]; then
        GSPO_CKPT+=(--save "$RUN_DIR/save" --save-interval 100000 --no-save-optim --no-save-rng)
    fi
fi

# The main run's router with its balancing frozen (ROUTER_MAIN_RL, common.sh: for v4 the bias rate 0, decision 1, and
# no balancing loss; for qb the quantile EMA at 1.0).
launch_rl "${PAR[@]}" "${MODEL_RL[@]}" "${MOE_BASE[@]}" "${ROUTER_MAIN_RL[@]}" "${TOKENIZER[@]}" "${RL[@]}" "${GSPO_OPT[@]}" \
          "${RECOMPUTE[@]}" "${LOG_RL[@]}" "${GSPO_LOG[@]}" "${GSPO_CKPT[@]}" "${WANDB[@]}" "${EXTRA[@]}"
