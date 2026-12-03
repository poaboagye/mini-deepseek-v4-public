# Shared by sft.sh and qat_4bit.sh (its QAD stage trains on the same lines): the SFT data, optimizer and validation.
# Sourced after common.sh. The data are the packed JSONL lines written by code/scripts/make_megatron_sft.py:
# Megatron's "identity" prompt format, user turn = question + "\n", assistant turn = the <think>/<answer> response +
# <|end_of_text|>, about 24 examples per 4,096-token line. The SFT dataset packs the examples itself and asserts that
# the dataloader builds no attention mask and no document-reset mask (sft_dataset.py L198:
# create_attention_mask and reset_attention_mask). The first is on by default, so --no-create-attention-mask-in-dataloader
# is required, as in Megatron's own SFT test (tests/functional_tests/.../hybrid_nemotron_v3_pico_7b_a1b_tp1_ep8_QAD_
# dgx_h100_1N8G/model_config.yaml L138); without it the rehearsal's SFT stopped before its first step (2026-11-26).
# Not used: --reset-attention-mask and --reset-position-ids (the dataset resets positions itself).
: "${SFT_DIR:?}"

# The warm-up is 320 samples (5 steps of 64), or a quarter of a shorter run (the rehearsal's QAD of 128 samples):
# Megatron asserts the warm-up is shorter than the decay (optimizer_param_scheduler.py), which stopped that QAD.
SFT_SAMPLES=${SFT_SAMPLES:-6656}  # 3 epochs of 2,210 lines, rounded up to whole steps of 64: 104 steps
SFT_DATA=(--sft --tokenizer-type SFTTokenizer --tokenizer-model "$TOKENIZER_DIR" --sft-tokenizer-prompt-format identity
          --no-create-attention-mask-in-dataloader
          --train-data-path "$SFT_DIR/sft_train.jsonl" --valid-data-path "$SFT_DIR/sft_valid.jsonl"
          --data-cache-path "${DATA_CACHE_DIR:-$RUN_DIR/data-cache}" --num-workers 2 --dataloader-type cyclic)

# The tested optimizer at the SFT rate (decision 4): 1e-5 peak, cosine to 1e-6, ~5 warm-up steps, 64 rows per step.
# SFT_MICRO_BATCH is lowered only for runs with a distillation teacher (qat_4bit.sh), whose loss holds full-vocabulary
# logits in fp32: 4,096 x 128,256 x 4 bytes = 2.1 GB per row and tensor. The 64-row step stays the same.
SFT_OPT=(--use-distributed-optimizer --overlap-grad-reduce --overlap-param-gather
         --micro-batch-size "${SFT_MICRO_BATCH:-8}" --global-batch-size 64 --train-samples "$SFT_SAMPLES"
         --optimizer adam --adam-beta1 0.9 --adam-beta2 0.95 --clip-grad 1 --weight-decay 0.1
         --lr 1e-5 --min-lr 1e-6 --lr-warmup-samples "$(( SFT_SAMPLES / 4 < 320 ? SFT_SAMPLES / 4 : 320 ))" --lr-decay-samples "$SFT_SAMPLES" --lr-decay-style cosine
         --cross-entropy-loss-fusion --cross-entropy-fusion-impl native --enable-experimental --bf16)

SFT_EVAL=(--eval-interval 35 --eval-iters 1)  # 46 validation lines: one batch of 64 covers them all
