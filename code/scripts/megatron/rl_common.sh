# Shared by gspo.sh and eval.sh: Megatron's RL loop (train_rl.py) on our tested model arrays. Sourced after common.sh.
# Built from Megatron's RL example (examples/rl/README.md, model_configs/common.sh, nemotron6_3b_moe.sh).
CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="$CODE_DIR:$PYTHONPATH"  # rl.megatron_agent, registered in Megatron's agent allowlist by our patch
: "${CURRICULUM_DIR:?}"
export CURRICULUM_DIR

# The logging of common.sh without --check-for-spiky-loss: train_rl.py's loss function then calls
# rerun_state_machine.is_spiky_loss (train_rl.py L165-172), which Megatron d6316eb45 does not define, so every RL
# update would stop with an AttributeError. (A "10x the first 100 losses" test does not suit the GSPO objective, which
# starts near 0, anyway; each trigger would re-run the step.) --check-for-large-grads stays.
LOG_RL=()
for flag in "${LOG[@]}"; do
    [ "$flag" = --check-for-spiky-loss ] || LOG_RL+=("$flag")
done

RL_SEQ=${RL_SEQ:-1536}  # prompt + answer. Megatron's RL inference at d6316eb45 has no per-answer limit
                        # (GenericGenerationArgs.max_tokens is never read), so this is the hard stop; the reward
                        # penalises answers from 768 tokens and gives -1 beyond 1,024 (rl/rewards.py)
IDENTITY_TEMPLATE="{% for message in messages %}{{ message['content'] }}{% endfor %}"  # decision 19, as in SFT

# The tested model arrays with the RL sequence length in place of 4,096 (one value, so no flag is set twice).
MODEL_RL=()
for ((i = 0; i < ${#MODEL[@]}; i++)); do
    if [ "${MODEL[$i]}" = --seq-length ]; then MODEL_RL+=(--seq-length "$RL_SEQ"); i=$((i + 1)); else MODEL_RL+=("${MODEL[$i]}"); fi
done
# The dynamic inference engine captures CUDA graphs, and with expert parallelism Megatron requires the decode-time
# expert padding (TextGenerationController: "--moe-pad-experts-for-cuda-graph-inference must be set when using CUDA
# graphs with expert parallelism"; the 8 x H100 pod's before-SFT evaluation stopped on it, 2026-11-26; one GPU, EP 1,
# never asked for it). "The capacity factor is set to the max that an expert could see during inference so no tokens
# are actually dropped" (transformer_config.py): the shapes are fixed, the routing is not changed. MoE models only:
# the control run's dense model (MODEL_FAMILY, common.sh) has no experts to pad.
if [ ${#MOE_BASE[@]} -gt 0 ]; then MODEL_RL+=(--moe-pad-experts-for-cuda-graph-inference); fi

TOKENIZER=(--tokenizer-type HuggingFaceTokenizer --tokenizer-model "$TOKENIZER_DIR" --chat-template "$IDENTITY_TEMPLATE")

# Sampling on-policy at temperature 1 with no truncation (Phase 0), no BOS (pretraining and SFT never had one),
# no packing (the GSPO sequence ratio refuses it), and the inference engine's limits.
RL_COMMON=(--perform-rl-step --mock-data
           --rl-default-temperature 1.0 --rl-default-top-k -1 --rl-default-top-p 1.0
           --rl-skip-bos-token --no-rl-use-sequence-packing
           --inference-max-seq-length "$RL_SEQ" --inference-max-requests 128
           --inference-dynamic-batching-max-requests 128 --inference-dynamic-batching-max-tokens 8192
           --inference-dynamic-batching-buffer-size-gb 20 --inference-logging-step-interval 200)
# RL_CUDA_GRAPHS=1: decode with CUDA graphs, with the flags of Megatron's RL example (examples/rl/README.md). Without
# them the engine logs "cuda graph OFF" at every step, and kernel launches dominate small batches (the 8 x H100 run:
# 68 ms per token at batch 1, B6). Off by default: the main run never tested them; the control run (row 33) uses them.
if [ "${RL_CUDA_GRAPHS:-0}" = 1 ]; then
    RL_COMMON+=(--cuda-graph-impl local --inference-dynamic-batching-num-cuda-graphs 1 --te-rng-tracker)
fi
# --inference-logging-step-interval 200: the engine prints its KV-cache use ("blocks: occupied X/Y") every 200 engine
# steps, the metrics reference's "KV cache usage during rollout". Not --inference-wandb-logging: the engine would
# then call W&B without a step number, which moves W&B's step counter under Megatron's scalars.
# The dynamic engine (the one RL uses) takes its limits from the --inference-dynamic-batching-* pair, not from
# --inference-max-requests (inference_config.py L363-364); without them it admits as many requests as the KV buffer
# has blocks. The rehearsal's shrunk model has so small a KV cache that this came to 81,916 requests, above the
# engine's token budget, and every RL run stopped at engine start (dynamic_context.py L757, 2026-11-26). The values
# are those of Megatron's RL example (examples/rl/model_configs/nemotron6_3b_moe.sh L63-64); 128 also holds one rank's
# share of a step's 512 rollouts on 8 GPUs (64).

launch_rl() {  # common.sh's launch() with Megatron's RL entry point (recorded in run_meta.txt)
    LAUNCH_ENTRY="$MEGATRON_PATH/train_rl.py"
    launch "$@"
}
