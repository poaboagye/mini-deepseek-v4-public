#!/usr/bin/env bash
# qwen_skeleton.sh: a Megatron checkpoint of Qwen2.5-Math-1.5B's shape with random weights (the control run, Ideas
# Backlog row 33; RUNBOOK part C). convert_qwen2_hf.py then puts the Hugging Face weights into it.
#
# Why a skeleton: Megatron d6316eb45 has no Hugging Face loader for Qwen (tools/checkpoint holds Mixtral's only, lab
# notebook 2026-11-25), and building and saving its model outside its entry points means its new run-config start-up,
# untested here. One iteration of Megatron's own pretrain_gpt.py, on mock data at learning rate 0, saves a checkpoint
# with exactly the keys, shapes, dtypes and metadata that gspo.sh and eval.sh load (the same model arrays, common.sh
# with MODEL_FAMILY=qwen2p5_math_1p5b). Its weights are replaced afterwards, so the step itself does not matter.
#
# Required: TOKENIZER_DIR (make_qwen_tokenizer.py's copy), RUN_DIR (the skeleton goes to $RUN_DIR/skeleton).
set -euo pipefail
export MODEL_FAMILY=qwen2p5_math_1p5b DATA_DIR="${DATA_DIR:-$RUN_DIR}" RUN_NAME="${RUN_NAME:-qwen_skeleton}"
source "$(dirname "$0")/common.sh"

SKELETON=(--mock-data --tokenizer-type HuggingFaceTokenizer --tokenizer-model "$TOKENIZER_DIR"
          --micro-batch-size 1 --global-batch-size 1 --train-iters 1 --eval-iters 0
          --eval-interval 1000   # Megatron divides train_iters by it even with no evaluation (training.py L5989; the
                                 # control pod's first try stopped there, 2026-12-01)
          --optimizer adam --lr 0 --min-lr 0 --lr-decay-style constant --bf16
          --save "$RUN_DIR/skeleton" --save-interval 1 --no-save-optim --no-save-rng
          --log-interval 1 --seed 1234 --distributed-timeout-minutes 30)

launch "${PAR[@]}" "${MODEL[@]}" "${SKELETON[@]}" "${EXTRA[@]}"
