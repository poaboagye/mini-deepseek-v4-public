# Shared flag arrays for every Megatron launch script of the mini DeepSeek V4 run.
#
# Built from the HF MoE handbook's tested launch script (first_run.sbatch in its companion gist; the line numbers
# below are that file's), with DeepSeek V4's router flags on top. The plan is
# pretraining/Full-Pipeline-Execution-Spec.md, section 1.2. "Never use an untested hyperparameter configuration...
# Use what worked."
#
# This file is sourced by the launch scripts in this directory; it is not run on its own.
# Required environment: MEGATRON_PATH (Megatron-LM checkout at d6316eb45), TOKENIZER_DIR, DATA_DIR, RUN_DIR, RUN_NAME.
# Optional: CKPT_DIR (main run), TRAIN_SAMPLES, WSD_DECAY_SAMPLES, EXIT_MINS, WANDB_PROJECT, NPROC, EXTRA_ARGS,
#           DRY_RUN=1 (print the arguments, one per line, instead of launching).

: "${MEGATRON_PATH:?}" "${TOKENIZER_DIR:?}" "${DATA_DIR:?}" "${RUN_DIR:?}" "${RUN_NAME:?}"

# The tested environment (L41-47).
export PYTHONPATH="$MEGATRON_PATH${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_MAX_CONNECTIONS=1 NVTE_ALLOW_NONDETERMINISTIC_ALGO=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_NVLS_ENABLE=0
export TRITON_CACHE_DIR="$RUN_DIR/triton-cache" TORCHINDUCTOR_CACHE_DIR="$RUN_DIR/inductor-cache"

# Parallelism (L53-54): expert parallel across the 8 GPUs, the distributed optimizer, no TP/PP/CP.
PAR=(--tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1
     --expert-model-parallel-size 8 --expert-tensor-parallel-size 1)

# The tested model shape (L60-68), unchanged. Embeddings stay tied: there is no untie flag.
MODEL=(--use-mcore-models --use-flash-attn --disable-bias-linear --transformer-impl transformer_engine
       --position-embedding-type rope --rotary-percent 1.0 --rotary-base 500000
       --rotary-seq-len-interpolation-factor 1 --normalization RMSNorm --swiglu --norm-epsilon 1e-5
       --num-layers 16 --hidden-size 2048 --ffn-hidden-size 8192
       --num-attention-heads 32 --group-query-attention --num-query-groups 4
       --kv-channels 64 --qk-layernorm --seq-length 4096 --max-position-embeddings 4096
       --attention-dropout 0 --hidden-dropout 0 --init-method-std 0.02)

# The tested MoE flags (L55-58) without their router, plus V4's SwiGLU clamp. Every layer is MoE, so there is no
# --moe-layer-freq. The router is added separately, so that the V4 and aux-loss arms differ in the router only.
MOE_BASE=(--num-experts 64 --moe-ffn-hidden-size 1024 --moe-router-topk 8
          --moe-token-dispatcher-type alltoall --moe-grouped-gemm
          --moe-router-dtype fp32 --moe-per-layer-logging
          --activation-func-clamp-value 10)

# MOE_BASE without the grouped expert GEMM, for the runs through Megatron's ModelOpt layer spec (qat_4bit.sh,
# distill.sh). That spec builds the experts as SequentialMLP (megatron/core/post_training/modelopt/gpt/model_specs.py),
# whose checkpoint keys are interchangeable with the grouped GEMM's (moe/experts.py, TEGroupedMLP.sharded_state_dict),
# and ModelOpt's own quantize.py turns --moe-grouped-gemm off the same way.
MOE_SEQ=()
for a in "${MOE_BASE[@]}"; do [ "$a" = --moe-grouped-gemm ] || MOE_SEQ+=("$a"); done

# The V4 router: sqrt(softplus) scores, bias-based balancing, a small sequence-level aux loss, routed scaling 2.5.
ROUTER_V4=(--moe-router-score-function sqrtsoftplus
           --moe-router-enable-expert-bias --moe-router-bias-update-rate 1e-3
           --moe-router-load-balancing-type seq_aux_loss --moe-aux-loss-coeff 1e-4
           --moe-router-topk-scaling-factor 2.5)
# The same router with the expert-bias update off, for GSPO and QAT (decision 1, confirmed by the rehearsal
# on 2026-11-26). With every advantage 0, the bias rule alone moved the GSPO policy: KL to the reference ~4.6e-4
# after one update, 0.0 with the rate at 0. QAD with it ended worse than plain 4-bit: KD loss 2.83e-3 against PTQ's
# 1.82e-3, 1.80e-3 with the rate at 0. The biases keep their trained values and still route.
ROUTER_V4_FROZEN=(); prev=
for a in "${ROUTER_V4[@]}"; do [ "$prev" = --moe-router-bias-update-rate ] && a=0; ROUTER_V4_FROZEN+=("$a"); prev=$a; done
# GSPO's router: the bias frozen and no balancing loss (rehearsal batch 9, 2026-11-26). With every advantage 0 and the
# bias frozen, the sequence-level balance loss alone still gave each update a gradient norm of ~1 (1.055 at the
# first) and moved the policy to KL 0.079 in 64 updates at 1e-5; with it off the gradient was exactly 0 (all
# 73,280,256 entries) and the policy did not move. The routing keeps its trained biases; MaxVio is still read.
ROUTER_V4_RL=(); prev=
for a in "${ROUTER_V4_FROZEN[@]}"; do
    case "$prev" in --moe-router-load-balancing-type) a=none ;; --moe-aux-loss-coeff) a=0 ;; esac
    ROUTER_V4_RL+=("$a"); prev=$a
done

# The tested router (L55-58), for the aux-loss arm of the balancing study.
ROUTER_AUX=(--moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-3)
# The main run's router (spec section 7's decision on the 8 x H100 pod, 2026-11-26): MAIN_ROUTER=v4 (the plan), aux
# (the handbook's tested aux-loss router) or qb (V4's scores with quantile balancing, moe_v4_qb.sh). Every stage that
# loads the main run's weights must route the same way: the score function, and for v4 the expert bias, are part of it.
ROUTER_V4_QB=(--moe-router-score-function sqrtsoftplus --moe-router-load-balancing-type quantile_balancing
              --moe-aux-loss-coeff 0 --moe-router-topk-scaling-factor 2.5)
# ROUTER_MAIN: pretraining, SFT, the evaluations, serving, distillation. ROUTER_MAIN_FROZEN (QAT) and ROUTER_MAIN_RL
# (GSPO) freeze the balancing: for v4 the bias rate 0 (decision 1) and for GSPO no balance loss (the drift fix); for qb
# the quantile EMA at 1.0, which keeps the bias exactly (finalize_model_grads._update_router_qb_beta; quantile balancing
# has no aux loss to remove); for aux, QAT keeps the aux loss (as QAD kept V4's) and GSPO turns it off.
case "${MAIN_ROUTER:-v4}" in
    v4)  ROUTER_MAIN=("${ROUTER_V4[@]}"); ROUTER_MAIN_FROZEN=("${ROUTER_V4_FROZEN[@]}"); ROUTER_MAIN_RL=("${ROUTER_V4_RL[@]}") ;;
    aux) ROUTER_MAIN=("${ROUTER_AUX[@]}"); ROUTER_MAIN_FROZEN=("${ROUTER_AUX[@]}")
         ROUTER_MAIN_RL=(--moe-router-load-balancing-type none --moe-aux-loss-coeff 0) ;;
    qb)  ROUTER_MAIN=("${ROUTER_V4_QB[@]}"); ROUTER_MAIN_FROZEN=("${ROUTER_V4_QB[@]}" --moe-router-quantile-balancing-ema 1.0)
         ROUTER_MAIN_RL=("${ROUTER_V4_QB[@]}" --moe-router-quantile-balancing-ema 1.0) ;;
    *)   echo "common.sh: MAIN_ROUTER must be v4, aux or qb (got '${MAIN_ROUTER}')" >&2; exit 2 ;;
esac

# Our data: separate training and validation files (not --split, which would split the training file again).
DATA=(--tokenizer-type HuggingFaceTokenizer --tokenizer-model "$TOKENIZER_DIR"
      --train-data-path "$DATA_DIR/fineweb_edu_llama32_train_text_document"
      --valid-data-path "$DATA_DIR/fineweb_edu_llama32_valid_text_document"
      --data-cache-path "${DATA_CACHE_DIR:-$RUN_DIR/data-cache}" --no-mmap-bin-files --num-workers 6
      --dataloader-type cyclic
      --reset-attention-mask --reset-position-ids)

# The tested optimizer (L73-79), sized to our 2.60B tokens: 634,880 samples = 1,240 steps of 512 x 4,096.
# TRAIN_SAMPLES is lowered only by the pre-registered time cap (spec section 1.4).
# Decision 2: the WSD decay is the last 20% (the Smol playbook: 10-20%, and shorter runs need the longer end).
TRAIN_SAMPLES=${TRAIN_SAMPLES:-634880}
WSD_DECAY_SAMPLES=${WSD_DECAY_SAMPLES:-$(( TRAIN_SAMPLES / 5 ))}
OPT=(--use-distributed-optimizer --overlap-grad-reduce --overlap-param-gather
     --micro-batch-size 8 --global-batch-size 512 --train-samples "$TRAIN_SAMPLES"
     --optimizer adam --adam-beta1 0.9 --adam-beta2 0.95 --clip-grad 1 --weight-decay 0.1
     --lr 5e-4 --min-lr 0 --lr-warmup-samples 2000 --lr-decay-samples "$TRAIN_SAMPLES"
     --lr-decay-style WSD --lr-wsd-decay-style linear --lr-wsd-decay-samples "$WSD_DECAY_SAMPLES"
     --cross-entropy-loss-fusion --cross-entropy-fusion-impl native --enable-experimental --bf16)

# The tested recomputation (L73-79). The overlap arm replaces it with selective recomputation.
RECOMPUTE=(--recompute-granularity full --recompute-method uniform --recompute-num-layers 1)

# The tested logging (L80-83), plus validation on the 1% hold-out and the metrics reference's flags.
# --rerun-mode validate_results is Megatron's default; it is written out to record it.
# --log-timers-to-tensorboard: without it Megatron prints the TFLOP/s and the step time in the text log only, and
# sends neither to TensorBoard or W&B (training.py L3988-3992, L4010-4016; the rehearsal's dense run had 21 scalar
# tags and neither of them). The step's timers go there only at --timing-log-level >= 1 (GSPO sets it).
# --log-memory-interval 10: Megatron prints peak reserved memory only after iterations 1 and 2, and TensorBoard has
# the current value only; this prints the full memory line (allocated, max allocated, reserved, max reserved) every
# 10 iterations (training.py L4131-4136): the overlap arm's "fits" decision reads it.
LOG=(--log-interval 1 --tensorboard-log-interval 1 --log-throughput --log-timers-to-tensorboard --log-memory-interval 10
     --log-num-zeros-in-grad --log-memory-to-tensorboard --log-params-norm --log-max-attention-logit
     --check-for-spiky-loss --check-for-large-grads --rerun-mode validate_results
     --manual-gc --manual-gc-interval 5 --distributed-timeout-minutes 60 --seed 1234)

# The same logging without manual garbage collection, for the ModelOpt distillation runs (QAD and the dense
# student): ModelOpt refuses --manual-gc (megatron/post_training/model_builder.py L484-486), and Megatron has no
# flag that turns it off again.
LOG_NO_GC=()
for ((i = 0; i < ${#LOG[@]}; i++)); do
    case "${LOG[i]}" in
        --manual-gc) ;;
        --manual-gc-interval) i=$((i + 1)) ;;
        *) LOG_NO_GC+=("${LOG[i]}") ;;
    esac
done

# Validation on the 1% hold-out, every 100 steps (pretraining). SFT sets its own (sft.sh).
EVAL=(--eval-interval 100 --eval-iters 5)

# Expert counts for MaxVio and dead experts, written under --save (training.py L3400-3428). MoE runs only.
LOG_MOE=(--save-tokens-per-expert-interval 100)
# The study arms stop at iteration 40, and Megatron writes the counts only on iterations divisible by the interval
# (training.py L3323-3324, L3428), so at 100 an arm would write none. Every 10 iterations gives each arm four
# snapshots (10, 20, 30, 40). The hook only copies the per-expert list the grouped GEMM already holds on the CPU
# (activation_logging.py L203-206): no GPU sync.
STUDY_LOG_MOE=(--save-tokens-per-expert-interval 10)

# Checkpoints: the MAIN RUN ONLY. Megatron also saves when a run stops at --exit-interval or --exit-duration-in-mins
# (training.py L4565-4612), so with this array a 40-iteration arm would write ~110 GB, and a shared --load would
# start the next arm from the last arm's weights. The time limit is the safety net under the 7.0 h cap (section 1.4).
CKPT=(--save "${CKPT_DIR:-$RUN_DIR/ckpt}" --load "${CKPT_DIR:-$RUN_DIR/ckpt}" --save-interval 200
      --exit-duration-in-mins "${EXIT_MINS:-435}")

# Every run that must start from a checkpoint (evaluations, serving, SFT, GSPO, QAT, the distillation evaluations):
# without this flag Megatron prints "could not find the metadata file ... will start from random" and carries on, so
# a wrong path gives numbers from random weights and exit 0 (the rehearsal's PTQ evaluation, 2026-11-26). Not on the
# pretraining runs, which start from scratch on purpose. check_flags.py refuses a load without it.
MUST_LOAD=(--exit-on-missing-checkpoint)

# The MoE study arms use this instead of CKPT: --save is needed for the expert counts, and Megatron asks for
# --save-interval with --save (arguments.py L1321-1323). Each arm has its own directory, no --load, and only a
# weights-only save at exit (~14 GB). Copy tokens_per_expert/ out, then delete the directory.
STUDY_SAVE=(--save "$RUN_DIR/save" --save-interval 100000 --no-save-optim --no-save-rng)

# The PyTorch Profiler on steps 50-53 (the main run); the trace goes to $RUN_DIR/torch_profile/rank-0.json.gz
# (training.py's trace_handler), not to TensorBoard. Megatron's --profile
# alone only marks the capture range for an external nsys ("nsys options should be specified in commandline");
# without --use-pytorch-profiler, and with no nsys wrapper, nothing would be captured. The nsys capture of the
# profiling window is a separate short run (RUNBOOK.md); the two profilers are mutually exclusive.
PROF=(--profile --use-pytorch-profiler --profile-step-start 50 --profile-step-end 53 --profile-ranks 0)
# The study arms' PyTorch Profiler window: ProfilerStep#36-#37 (iterations 36-37, one warm-up step before; the
# schedule counts from the launch, profile_report.py), clear of the expert-count
# snapshots at 10/20/30/40 and of the save at 40. The metrics reference compares AllToAll time with the forced-even
# arm and the communication fraction with NVLink off, so every arm but V4 records a timeline; the V4 arm takes the
# nsys capture instead (RUNBOOK B1; Megatron runs one profiler or the other), and the main run's window covers V4's
# timeline. Output: $RUN_DIR/torch_profile/rank-0.json.gz, read by code/scripts/profile_report.py.
PROF_ARM=(--profile --use-pytorch-profiler --profile-step-start 36 --profile-step-end 38 --profile-ranks 0)

# Logging (decision 13, revised 2026-11-25): Megatron's own W&B logging. Megatron sends the training scalars to W&B
# only inside its TensorBoard branch (training.py L3776), so --tensorboard-dir is required too; its event files are
# the local record (the memory statistics go there only). --wandb-save-dir is always given, because without it
# Megatron builds the path from --save, which some runs do not have. Log in with `wandb login` on the pod; the key
# never goes into a script, a log or a commit.
WANDB=(--tensorboard-dir "$RUN_DIR/tb" --wandb-project "${WANDB_PROJECT:-mini-deepseek-v4}"
       --wandb-exp-name "$RUN_NAME" --wandb-save-dir "$RUN_DIR/wandb")

# The model family, set after every array above, so it replaces them. "ours" (the default): the arrays above. "qwen2p5_math_1p5b": the control run (Ideas Backlog row
# 33; decided 2026-11-30), Qwen2.5-Math-1.5B, a dense model, through the same RL and evaluation scripts (gspo.sh,
# eval.sh), so the comparison changes the model and nothing in the pipeline. The shape is the model's config.json
# (revision 4a83ca6e: 28 layers, hidden 1,536, FFN 8,960, 12 heads in 2 key-value groups of 128 dims, RoPE base
# 10,000, RMSNorm 1e-6, tied embeddings, so no untie flag); the other flags are Megatron's own RL example for this
# model family (examples/rl/model_configs/qwen_2p5_math_7b.sh). One GPU (NPROC 1 unless set): no expert, tensor or
# pipeline parallelism, and no MoE, router or recomputation flags (1.5B fits an H100 without recomputing).
case "${MODEL_FAMILY:-ours}" in
    ours) ;;
    qwen2p5_math_1p5b)
        NPROC=${NPROC:-1}
        PAR=(--tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1)
        MODEL=(--use-mcore-models --use-flash-attn --transformer-impl transformer_engine
               --disable-bias-linear --add-qkv-bias --normalization RMSNorm --norm-epsilon 1e-6 --swiglu
               --position-embedding-type rope --rotary-percent 1.0 --rotary-base 10000
               --num-layers 28 --hidden-size 1536 --ffn-hidden-size 8960
               --num-attention-heads 12 --group-query-attention --num-query-groups 2 --kv-channels 128
               --seq-length 4096 --max-position-embeddings 4096 --make-vocab-size-divisible-by 128
               --attention-softmax-in-fp32 --no-masked-softmax-fusion --attention-dropout 0 --hidden-dropout 0
               --ckpt-format torch)
        # --ckpt-format torch: Megatron's single-file checkpoint, the format of the converted model
        # (convert_qwen2_hf.py edits a skeleton saved by qwen_skeleton.sh) and of Megatron's own RL example for this
        # model family; every load and save of the control run uses it.
        MOE_BASE=(); MOE_SEQ=(); ROUTER_MAIN=(); ROUTER_MAIN_FROZEN=(); ROUTER_MAIN_RL=(); RECOMPUTE=() ;;
    *)  echo "common.sh: MODEL_FAMILY must be ours or qwen2p5_math_1p5b (got '${MODEL_FAMILY}')" >&2; exit 2 ;;
esac

# Extra arguments, appended last (argparse keeps the last value): the 1-GPU rehearsal shrinks the model this way.
read -r -a EXTRA <<< "${EXTRA_ARGS:-}"

# Record what ran (the audit trail), then launch.
record_run() {
    mkdir -p "$RUN_DIR"
    {
        echo "run: $RUN_NAME"
        echo "started_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
        echo "script: $(basename "$0") sha256 $(sha256sum "$0" | cut -d' ' -f1)"
        echo "common.sh sha256: $(sha256sum "${BASH_SOURCE[0]}" | cut -d' ' -f1)"
        echo "megatron_commit: $(git -C "$MEGATRON_PATH" rev-parse HEAD 2>/dev/null || echo unknown)"
        if [ -f "$DATA_DIR/manifest.json" ]; then
            echo "data_manifest sha256: $(sha256sum "$DATA_DIR/manifest.json" | cut -d' ' -f1)"
        fi
        echo "env: NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-} NPROC=${NPROC:-8} LAUNCH_PREFIX=${LAUNCH_PREFIX:-}"
        echo "entry: $LAUNCH_ENTRY"
        echo "args:"
        printf '  %s\n' "$@"
    } > "$RUN_DIR/run_meta.txt"
}

# The program torchrun starts: pretrain_gpt.py, unless a script sets LAUNCH_ENTRY after sourcing this file to one of
# Megatron's own tools (ModelOpt's quantize.py, the inference benchmarks). Set here, so a value exported in the shell
# can never change what a script runs.
LAUNCH_ENTRY="$MEGATRON_PATH/pretrain_gpt.py"

launch() {
    if [ "${DRY_RUN:-0}" = 1 ]; then
        echo "entry: $LAUNCH_ENTRY" >&2    # for check_flags.py: each entry's own parser, at its world size
        echo "nproc: ${NPROC:-8}" >&2
        printf '%s\n' "$@"
        return 0
    fi
    record_run "$@"
    # LAUNCH_PREFIX (optional) wraps the run, e.g. in nsys (RUNBOOK.md, B1); it is split into words on purpose.
    # shellcheck disable=SC2086
    exec ${LAUNCH_PREFIX:-} python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="${NPROC:-8}" \
        "$LAUNCH_ENTRY" "$@"
}
