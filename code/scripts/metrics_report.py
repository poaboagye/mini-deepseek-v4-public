"""Every row of the metrics reference, with what produces it and its status: the coverage check, and (after the
run) the frame of the final metrics report.

The rows are read from pretraining/Metrics-and-Monitoring-Reference.md itself (the code blocks of each section), so
a row added to the reference shows up here as NO PRODUCER until it is mapped. Each mapping names the producer (the
flag, script or step), where its output lands, and a status:
  verified  produced on the 1 x H100 rehearsal and its output checked
  built     the producer exists and its tests pass; its rehearsal output is still to be checked
  todo      not built yet
  8-gpu     needs the 8-GPU pod (expert parallelism, NVLink); its configuration is checked
  manual    a step a person takes (RUNBOOK), e.g. reading 10 answers
  config    a fixed setting or fact, checked by tests or check_flags.py
  done      done before the GPU run (data validation on the laptop, 2026-11-25)
  n/a       not applicable for the reason the reference itself gives
  claim     a "what not to claim" correction: a guard for the write-up, not a metric

Usage: python -I metrics_report.py [--reference FILE] [--status todo,built] [--json OUT]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

REFERENCE = Path(__file__).resolve().parents[2] / "pretraining" / "Metrics-and-Monitoring-Reference.md"
HEADERS = {"Flag", "Metric", "Run", "Check", "Item", "Tool", "Measurement", "Trigger", "Tier", "When", "Failure",
           "Condition", "Claim in original docs"}

# (section substring, row-name prefix, status, producer -> output). Matched case-insensitively, first match wins.
MAP = [
    # Stage 1: Megatron flags
    ("Megatron Flags", "--log-throughput", "verified", "LOG -> log + TB/W&B 'throughput' (with --log-timers-to-tensorboard)"),
    ("Megatron Flags", "--log-params-norm", "verified", "LOG -> log + TB/W&B 'params-norm'"),
    ("Megatron Flags", "--log-num-zeros-in-grad", "verified", "LOG -> log + TB/W&B 'num-zeros'"),
    ("Megatron Flags", "--moe-per-layer-logging", "verified", "MOE_BASE -> TB/W&B moe/*load_balancing_loss_layer_*"),
    ("Megatron Flags", "--save-tokens-per-expert-interval", "verified", "arms every 10, main 100, SFT 26, GSPO every step -> <save>/tokens_per_expert/"),
    ("Megatron Flags", "--moe-router-topk-scaling-factor", "config", "ROUTER_V4 (check_flags.py)"),
    ("Megatron Flags", "--check-for-spiky-loss", "verified", "LOG (pretraining, SFT); off in RL: Megatron's RL loss calls a missing method (LOG_RL)"),
    ("Megatron Flags", "--check-for-large-grads", "config", "LOG -> Megatron re-runs a step and logs it"),
    ("Megatron Flags", "--log-max-attention-logit", "verified", "LOG -> TB/W&B 'max_attention_logit' (not in inference-only eval)"),
    ("Megatron Flags", "--rerun-mode", "config", "LOG (Megatron's default, written out)"),
    ("Megatron Flags", "--reset-attention-mask", "config", "DATA (pretraining only; SFT packs itself)"),
    ("Megatron Flags", "--reset-position-ids", "config", "DATA (pretraining only)"),
    ("Megatron Flags", "--tensorboard-dir", "verified", "WANDB array -> $RUN_DIR/tb"),
    ("Megatron Flags", "--wandb-project", "verified", "WANDB array -> W&B project mini-deepseek-v4 (online runs)"),
    ("Megatron Flags", "--profile", "verified", "PROF (main run 50-53), PROF_ARM (arms 37-38) -> torch_profile/rank-0.json.gz"),
    # Stage 1: training metrics
    ("Training Metrics (Every Step", "Training loss", "verified", "log + TB/W&B 'lm loss'"),
    ("Training Metrics (Every Step", "Validation loss", "verified", "EVAL every 100 -> 'validation loss at iteration'"),
    ("Training Metrics (Every Step", "Gradient norm", "verified", "log + TB/W&B 'grad-norm'; monitor: spike > 10x"),
    ("Training Metrics (Every Step", "Gradient zeros", "verified", "log + TB/W&B 'num-zeros'"),
    ("Training Metrics (Every Step", "LR", "verified", "log + TB/W&B 'learning-rate'"),
    ("Training Metrics (Every Step", "Tokens processed", "built", "consumed samples x 4,096 -> run_report.py"),
    ("Training Metrics (Every Step", "TFLOP/s per GPU", "verified", "log + TB/W&B 'throughput'"),
    ("Training Metrics (Every Step", "Tokens/sec", "built", "global batch x seq / step time -> run_report.py"),
    ("Training Metrics (Every Step", "Step time", "verified", "log + TB/W&B 'iteration-time'"),
    ("Training Metrics (Every Step", "Perplexity", "verified", "the validation line's 'lm loss PPL'"),
    # Stage 1: MoE-specific
    ("MoE-Specific Metrics (Every 100", "MaxVio per layer", "verified", "router_watch.py counts -> maxvio.jsonl; monitor: > 2, > 2x baseline"),
    ("MoE-Specific Metrics (Every 100", "Tokens per expert", "verified", "tokens_per_expert/rank*.jsonl"),
    ("MoE-Specific Metrics (Every 100", "Dead experts", "verified", "router_watch.py counts; monitor: an expert with 0 tokens"),
    ("MoE-Specific Metrics (Every 100", "Rogue experts", "built", "one activation dump after pretraining -> expert_watch.py (per-expert output norms)"),
    ("MoE-Specific Metrics (Every 100", "Aux loss per layer", "verified", "TB/W&B moe/*load_balancing_loss_layer_*"),
    ("MoE-Specific Metrics (Every 100", "Router z-loss", "built", "not trained with z-loss; computed from the routing trace's logits (mean logsumexp^2)"),
    ("MoE-Specific Metrics (Every 100", "Expert bias spread", "built", "checkpoint_router_bias.py --all on the main run's checkpoints (B2)"),
    ("MoE-Specific Metrics (Every 100", "Routing entropy", "built", "routing trace (B4, B5) -> router_watch.py trace -> routing.jsonl"),
    ("MoE-Specific Metrics (Every 100", "Max1/Max2", "built", "router_watch.py trace 'max1_over_max2'"),
    ("MoE-Specific Metrics (Every 100", "Load balance throughput", "built", "run_report.py: V4 arm vs forced-even TFLOP/s"),
    # Stage 1: throughput and efficiency
    ("Throughput and Efficiency", "MFU", "built", "run_report.py (Megatron's TFLOP/s / 989.4, and 6 x P_active x tokens/s)"),
    ("Throughput and Efficiency", "Communication fraction", "built", "profile_report.py on torch_profile traces"),
    ("Throughput and Efficiency", "AllToAll time", "built", "profile_report.py (arms' and main run's traces)"),
    ("Throughput and Efficiency", "AllGather time", "built", "profile_report.py (exposed vs overlapped)"),
    ("Throughput and Efficiency", "Throughput ratio", "built", "run_report.py: MoE / dense"),
    # Stage 1: GPU-level
    ("GPU-Level", "GPU utilization", "verified", "gpu.csv (nvidia-smi every 10 s) -> run_report.py"),
    ("GPU-Level", "GPU temperature", "verified", "gpu.csv; monitor: > 83 C"),
    ("GPU-Level", "HBM memory used", "verified", "gpu.csv memory.used; TB mem-* tags"),
    ("GPU-Level", "Peak allocated", "verified", "TB 'mem-max-allocated-bytes'; log memory lines; monitor: > 70 GB"),
    ("GPU-Level", "Peak reserved", "built", "--log-memory-interval 10 -> the log's 'max reserved'"),
    ("GPU-Level", "ECC errors", "verified", "gpu.csv; gpu_health_check.py; monitor: > 0"),
    ("GPU-Level", "Power draw", "verified", "gpu.csv; monitor: > 700 W"),
    # Stage 1: memory model
    ("Memory Model", "Parameter memory", "built", "estimate (spec section 0) vs Megatron's theoretical report and max allocated -> run_report.py"),
    ("Memory Model", "Optimizer memory", "built", "as above"),
    ("Memory Model", "Activation memory", "built", "max allocated minus model state -> run_report.py"),
    ("Memory Model", "Model state per GPU", "built", "Megatron's theoretical report vs max allocated -> run_report.py"),
    ("Memory Model", "Expert local memory", "built", "parameter counts in the log -> run_report.py"),
    ("Memory Model", "Checkpoint size", "verified", "du of each iter_* (rehearsal: 1.0 GB full, 165 MB weights-only) -> run_report.py --sizes"),
    ("Memory Model", "CuriosLM memory model", "built", "the formula, evaluated beside the measured peak -> run_report.py"),
    # Stage 1: balancing study
    ("Balancing Study", "Dense baseline", "verified", "dense_baseline.sh (rehearsal row 1) -> run_report.py table"),
    ("Balancing Study", "Forced-even", "verified", "moe_forced_even.sh; profiler 37-38 -> run_report.py, profile_report.py"),
    ("Balancing Study", "Aux loss", "verified", "moe_aux.sh; counts every 10 -> MaxVio"),
    ("Balancing Study", "V4 router", "verified", "moe_v4router.sh; counts every 10; nsys 36-38 (B1)"),
    ("Balancing Study", "NVLink-off", "verified", "moe_nvlink_off.sh (NCCL_P2P_DISABLE=1); profiler 37-38"),
    ("Balancing Study", "Overlap test", "8-gpu", "moe_overlap_test.sh needs expert parallelism; config built at EP 8 (check_flags)"),
    # Stage 2: SFT
    ("Training Metrics (Every Step)", "Training loss", "verified", "sft.sh log + TB/W&B (rehearsal row 10: 7.73 -> 6.75)"),
    ("Training Metrics (Every Step)", "Gradient norm", "verified", "log + TB/W&B"),
    ("Training Metrics (Every Step)", "LR", "verified", "log + TB/W&B (cosine)"),
    ("Training Metrics (Every Step)", "Tokens/sec", "built", "run_report.py"),
    ("Training Metrics (Every Step)", "Step time", "verified", "TB/W&B 'iteration-time'"),
    ("Training Metrics (Every Step)", "Peak GPU memory", "verified", "TB mem-max-allocated-bytes; --log-memory-interval"),
    ("SFT-Specific", "Format compliance", "built", "eval.sh EVAL_CKPT_STEP=35/70/104 with dev_eval_env.yaml -> greedy_format_ok"),
    ("SFT-Specific", "Instruction following", "manual", "read 10 answers' text in eval_results.jsonl (greedy_response)"),
    ("SFT-Specific", "Response length", "built", "eval_results.jsonl greedy_tokens"),
    ("SFT-Specific", "Expert MaxVio", "built", "SFT counts every 26 -> router_watch.py counts (B4)"),
    ("SFT-Specific", "Expert dead count", "built", "as above; monitor"),
    ("SFT-Specific", "Perplexity", "built", "SFT validation PPL (verified) and lm_eval.sh on the pretraining hold-out"),
    ("MoE-Specific SFT", "Expert routing entropy", "built", "routing trace at SFT start (B4) -> routing.jsonl"),
    ("MoE-Specific SFT", "Per-expert token dist", "built", "SFT counts vs the main run's"),
    ("MoE-Specific SFT", "Router bias drift", "built", "checkpoint_router_bias.py --base pretrain (B4)"),
    ("MoE-Specific SFT", "MaxVio trend", "built", "SFT maxvio.jsonl; monitor > 2x baseline"),
    ("Evaluation Checkpoints", "Before SFT", "built", "eval.sh on the pretraining checkpoint (B3)"),
    ("Evaluation Checkpoints", "After SFT", "built", "eval.sh heldout_eval_env.yaml (greedy + pass@1-8), format from the dev split, text for the manual 10"),
    ("Evaluation Checkpoints", "During GSPO", "verified", "the in-run evaluation every 50 steps (greedy 200/set) and gsm8k_pass8 (pass@1-8 on 50)"),
    ("Evaluation Checkpoints", "After GSPO", "built", "eval.sh heldout_eval_env.yaml (B5)"),
    ("Evaluation Checkpoints", "After QAT", "n/a", "not measured (decided 2026-11-26): ModelOpt's 4-bit attention cannot run in Megatron's dynamic inference engine; QAT judged by qat_4bit.sh eval (loss, KL)"),
    ("Evaluation Checkpoints", "After 4-bit quantize", "verified", "qat_4bit.sh eval: bf16 / ptq / qad loss and KL"),
    ("Evaluation Checkpoints", "Sampling (decision 7)", "config", "greedy top_k 1; samples at T 1, no top-k/top-p (rl_common.sh, the agent)"),
    ("Evaluation Checkpoints", "28 flagged MATH problems", "verified", "9 dropped, 19 excluded; the agent logs '19 excluded (decision 11a)'"),
    # Stage 3: GSPO every step
    ("Every-Step Metrics", "Mean reward", "verified", "step_stats.jsonl reward_mean; W&B mean_reward"),
    ("Every-Step Metrics", "Reward std", "verified", "step_stats.jsonl reward_std; monitor: = 0"),
    ("Every-Step Metrics", "Mean advantage", "built", "W&B mean_advantage; rollouts.jsonl 'advantage' (Megatron's formula)"),
    ("Every-Step Metrics", "KL divergence", "verified", "seq_stats kl; W&B rl/seq_kl; gspo_run_report.py"),
    ("Every-Step Metrics", "Clip fraction", "verified", "seq_stats clipped; W&B rl/clipped_sequences; gspo_run_report.py by k"),
    ("Every-Step Metrics", "Policy loss", "verified", "the GSPO 'lm loss' (the objective)"),
    ("Every-Step Metrics", "Mean response length", "built", "step_stats.jsonl length_mean"),
    ("Every-Step Metrics", "Length, correct vs wrong", "verified", "step_stats mixed_correct/wrong_length_p50 and the gap"),
    ("Every-Step Metrics", "Answer spread", "verified", "step_stats answer_spread (rehearsal: 8.58 nats)"),
    ("Every-Step Metrics", "Answers per group", "built", "step_stats answers_per_group and distinct_texts_per_group"),
    ("Every-Step Metrics", "Sequence ratio", "verified", "seq_stats log_ratio (first update exactly 1 on the rehearsal)"),
    ("Every-Step Metrics", "Ratio by mini-batch k", "verified", "gspo_run_report.py max |s - 1| and clipping by k"),
    ("Every-Step Metrics", "Gradient norm", "verified", "TB/W&B grad-norm; monitor"),
    ("Every-Step Metrics", "KL (median and p99)", "verified", "gspo_run_report.py"),
    ("Every-Step Metrics", "Response length p50", "verified", "step_stats length_p50"),
    ("Every-Step Metrics", "Response length p99", "verified", "step_stats length_p99"),
    ("Every-Step Metrics", "Response length max", "verified", "step_stats length_max (1,508 + prompt = the 1,536 stop)"),
    ("Every-Step Metrics", "Generation time", "verified", "timers rl/rollout-collection (timing level 1) -> TB/W&B"),
    ("Every-Step Metrics", "Update time", "verified", "timers forward-backward, optimizer -> TB/W&B"),
    ("Every-Step Metrics", "Engine suspend", "verified", "one model, no weight sync: the log's 'dynamic engine suspended ... in N sec'; timers rl/sync-rollout-state, all-grads-sync"),
    # Stage 3: every 50 steps
    ("Every-50-Step", "Held-out accuracy", "verified", "in-run evaluation (greedy, 200 per set) -> W&B <set>_eval_mean_greedy_correct"),
    ("Every-50-Step", "pass@1 through pass@8", "verified", "gsm8k_pass8 agent (50 problems, 8 samples) in curriculum_env.yaml"),
    ("Every-50-Step", "Format compliance", "verified", "in-run evaluation: curriculum_eval_mean_greedy_format_ok; monitor 90%"),
    ("Every-50-Step", "Solve rate per group", "verified", "step_stats group_coverage"),
    ("Every-50-Step", "All-correct rate", "verified", "step_stats all_correct_share"),
    ("Every-50-Step", "Mixed-group share", "verified", "step_stats mixed_group_share; monitor < 30%"),
    ("Every-50-Step", "Groups skipped", "verified", "step_stats groups_skipped_share"),
    ("Every-50-Step", "Curriculum tier", "verified", "step_stats tier_position; curriculum_state.json"),
    ("Free-Score Floors", "", "config", "the checker audit's floors (logs/checker_audit_20261125.txt)"),
    # Stage 3: MoE-specific RL, rollouts, mismatch
    ("MoE-Specific RL", "MaxVio per layer", "built", "GSPO counts every step (step 1 = baseline) -> router_watch.py; monitor > 2x"),
    ("MoE-Specific RL", "Expert token distribution", "built", "GSPO counts, first vs last step"),
    ("MoE-Specific RL", "Routing entropy", "built", "routing traces at GSPO start (B5) and end (end-of-RL trace, todo)"),
    ("MoE-Specific RL", "Dead experts", "built", "GSPO counts; monitor"),
    ("MoE-Specific RL", "Router bias change", "built", "checkpoint_router_bias.py --base sft (B5)"),
    ("MoE-Specific RL", "Rollout throughput", "built", "W&B toks/s; rollouts.jsonl tokens / rollout timer -> run_report.py"),
    ("MoE-Specific RL", "Step time breakdown", "built", "timers (generation, update, sync) -> TB/W&B"),
    ("Rollout / Inference", "Rollout tokens/sec", "built", "rollouts.jsonl tokens / the rollout timer"),
    ("Rollout / Inference", "Rollout time / step", "verified", "timers rl/rollout-collection-time, rl/collect-rollouts-time"),
    ("Rollout / Inference", "KV cache usage", "verified", "--inference-logging-step-interval 200 -> 'blocks: occupied' (7 lines in a calibration run)"),
    ("Rollout / Inference", "Every rollout saved", "built", "rollouts.jsonl (question, response, reward, advantage, step) + rollout_logprobs.jsonl"),
    ("RL Mismatch", "Sampler–learner gap", "verified", "seq_stats gap; W&B rl/sampler_learner_gap and mean_inf_train_prob_abs_diff (rehearsal 0.0133)"),
    ("RL Mismatch", "Train-inference KL", "verified", "seq_stats d3; W&B rl/sampler_learner_d3"),
    ("RL Mismatch", "Routing flip rate", "n/a", "the reference: 'Not measured in this run (spec 3.10)'"),
    ("RL Mismatch", "IS weight variance", "verified", "seq_stats w2 (E[w^2] 1.0009 on the rehearsal)"),
    ("RL Mismatch", "D₃ diagnostic", "verified", "gspo_run_report.py d3 mean and peak/median"),
    ("RL Response Length", "", "config", "rl/rewards.py (tests): penalty 768 -> 1,024; the hard stop is 1,536 tokens prompt + answer"),
    ("Adaptive Difficulty", "", "config", "rl/curriculum.py and the tier files (tests); solve rate = share correct"),
    ("MoE Routing Stability", "Step 1", "built", "MaxVio per layer > 2x baseline: run_monitor.py"),
    ("MoE Routing Stability", "Step 2", "built", "per-expert counts: router_watch.py counts"),
    ("MoE Routing Stability", "Step 3", "manual", "the ladder on an alarm: beta 0.05, then halve the rate (restart with EXTRA_ARGS)"),
    ("RL Checkpoints", "Weights in fp32", "verified", "GSPO's full checkpoints hold the fp32 main weights (optimizer state)"),
    ("RL Checkpoints", "Optimizer state", "verified", "saved, and resumed since the fix (rehearsal: loaded at iteration 8)"),
    ("RL Checkpoints", "Curriculum state", "verified", "curriculum_state.json each step (7.5 KB on the rehearsal)"),
    ("RL Checkpoints", "RNG states", "verified", "Megatron's checkpoint; resumed since the fix (rehearsal)"),
    ("RL Checkpoints", "Restart test", "built", "stop at step N, resume, compare step N+1 with an uninterrupted run (rehearsal row 5)"),
    # Stage 4 and 5
    ("Stage 4: QAT", "Held-out perplexity", "verified", "qat_4bit.sh eval (rehearsal: bf16 6.7945, PTQ 6.7982, QAD 6.7957)"),
    ("Stage 4: QAT", "Perplexity gap", "verified", "the three evaluations' losses and KL (bf16 KL 0)"),
    ("Stage 4: QAT", "Expert weight distribution", "verified", "qat_weights_report.py: the INT4 code histogram (symmetric on the rehearsal)"),
    ("Stage 4: QAT", "Quantization error", "verified", "qat_weights_report.py: per-layer MSE and relative error (11.7% on the rehearsal)"),
    ("Stage 4: QAT", "Fake-quant vs real kernel", "verified", "qat_weights_report.py: dequantize-then-BF16 from ModelOpt's codes, gap 0.0 (no INT4 kernel in our stack)"),
    ("Stage 5: Distillation", "Teacher quality", "verified", "distill.sh eval teacher (rehearsal CE 7.480) and the before-SFT evaluation"),
    ("Stage 5: Distillation", "Distillation data", "config", "the same tokens and order for both students (distill.sh)"),
    ("Stage 5: Distillation", "Student with teacher", "verified", "distill.sh kd arm + eval (rehearsal: CE 7.808, KL 0.215)"),
    ("Stage 5: Distillation", "Student without teacher", "verified", "distill.sh ce arm + eval (rehearsal: CE 7.828, KL 0.293)"),
    ("Stage 5: Distillation", "Quality comparison", "verified", "the three evaluations' CE and KL"),
    ("Stage 5: Distillation", "Model size comparison", "built", "parameter counts in the logs"),
    # Profiling
    ("Three Tools", "PyTorch Profiler", "verified", "PROF/PROF_ARM -> torch_profile/rank-0.json.gz (3.9 MB on the rehearsal)"),
    ("Three Tools", "Nsight Systems", "built", "the V4 arm's nsys capture (B1); rehearsed in row 5"),
    ("Three Tools", "Nsight Compute", "n/a", "the reference: only if MFU looks wrong; counter access recorded by pod_setup"),
    ("What to Capture", "Total step time", "built", "profile_report.py"),
    ("What to Capture", "NCCL collective time", "built", "profile_report.py by collective"),
    ("What to Capture", "GEMM time", "built", "profile_report.py"),
    ("What to Capture", "Memory-bound ops", "built", "profile_report.py"),
    ("What to Capture", "Idle gaps", "built", "profile_report.py (timeline)"),
    ("What to Capture", "Actual NVLink bandwidth", "8-gpu", "nccl-tests alltoall busbw (required before B1)"),
    ("What to Capture", "Kernel-level roofline", "n/a", "the reference: ncu only if MFU looks wrong"),
    ("Conditional Profiling", "MaxVio spikes above 2", "built", "monitor alarm -> the activation dump and expert_watch.py"),
    ("Conditional Profiling", "Loss jumps 10", "built", "Megatron's detector and the monitor"),
    ("Conditional Profiling", "MFU drops below", "n/a", "conditional: ncu for 1-2 steps"),
    ("Conditional Profiling", "Need exact reproducibility", "n/a", "conditional: --deterministic-mode"),
    # NVLink-off, infrastructure
    ("NVLink-Off Comparison", "TFLOP/s per GPU", "verified", "the arm's log (rehearsal row 1)"),
    ("NVLink-Off Comparison", "MFU", "built", "run_report.py"),
    ("NVLink-Off Comparison", "AllToAll time", "built", "profile_report.py on the arm's trace (PROF_ARM)"),
    ("NVLink-Off Comparison", "Communication fraction", "built", "profile_report.py"),
    ("NVLink-Off Comparison", "Step time", "verified", "the arm's log"),
    ("Pre-Training Infrastructure", "GPU health", "built", "gpu_health_check.py (replaces dcgmi, not in the image)"),
    ("Pre-Training Infrastructure", "NCCL AllToAll bandwidth", "8-gpu", "nccl-tests v2.21.1 alltoall_perf, P2P on and off (required)"),
    ("Pre-Training Infrastructure", "GPU count", "verified", "pod_setup.sh step 1"),
    ("Pre-Training Infrastructure", "Disk space", "verified", "pod_setup.sh (network FS: the volume size is the real limit)"),
    ("Pre-Training Infrastructure", "Data integrity", "verified", "pod_setup.sh SHA-256 of all 24 files"),
    # Evidence portfolio
    ("Evidence Portfolio", "1.", "manual", "the architecture diagram"),
    ("Evidence Portfolio", "2.", "verified", "W&B/TB loss curves, dense and MoE"),
    ("Evidence Portfolio", "3.", "built", "the stages' TB files (GSPO's loss is the policy objective)"),
    ("Evidence Portfolio", "4.", "built", "tokens_per_expert -> a 64-expert bar chart in the final report"),
    ("Evidence Portfolio", "5.", "built", "maxvio.jsonl over steps"),
    ("Evidence Portfolio", "6.", "built", "run_report.py balancing table"),
    ("Evidence Portfolio", "7.", "built", "run_report.py MFU"),
    ("Evidence Portfolio", "8.", "built", "profile_report.py"),
    ("Evidence Portfolio", "9.", "built", "run_report.py + profile_report.py, NVLink on vs off"),
    ("Evidence Portfolio", "10.", "verified", "step_stats reward over steps"),
    ("Evidence Portfolio", "11.", "built", "eval_base, eval_sft, eval_gspo"),
    ("Evidence Portfolio", "12.", "verified", "seq_stats KL / W&B"),
    ("Evidence Portfolio", "13.", "verified", "step_stats lengths"),
    ("Evidence Portfolio", "14.", "built", "routing traces at GSPO start and end, counts"),
    ("Evidence Portfolio", "15.", "built", "qat_4bit.sh evaluations"),
    ("Evidence Portfolio", "16.", "built", "distill.sh evaluations"),
    ("Evidence Portfolio", "17.", "built", "greedy_response text in eval_results.jsonl, before and after GSPO"),
    ("Evidence Portfolio", "18.", "verified", "the repository and run_meta.txt"),
    ("Evidence Portfolio", "19.", "todo", "a data provenance YAML from the manifests"),
    ("Evidence Portfolio", "20.", "built", "run_meta.txt and the weights' SHA-256 (B7)"),
    ("Evidence Portfolio", "21.", "verified", "the same-weights gap over training (fixed patch)"),
    ("Evidence Portfolio", "22.", "verified", "gspo_run_report.py by k"),
    ("Evidence Portfolio", "23.", "manual", "the lab notebook's MiniMind entries"),
    ("Evidence Portfolio", "24.", "built", "bf16_update_reach.py: SFT vs the GSPO bf16 weights-only save (fp16 needs per-weight fp32 values: flat optimizer buckets)"),
    # Gate, data, serving
    ("SFT → RL Transition Gate", "GSM8K accuracy", "built", "eval_sft greedy, 200"),
    ("SFT → RL Transition Gate", "Format compliance", "built", "eval_sft dev split; monitor 50%"),
    ("SFT → RL Transition Gate", "Group signal check", "built", "eval.sh's curriculum batch -> step_stats.jsonl mixed_group_share"),
    ("SFT → RL Transition Gate", "Reference model setup", "verified", "--pretrained-checkpoint = SFT as the reference (log: 'attempting to finetune')"),
    ("SFT → RL Transition Gate", "First RL step", "verified", "finite loss, grad norm (rehearsal)"),
    ("SFT → RL Transition Gate", "Sequence ratio", "verified", "exactly 1 on the first mini-batch (rehearsal)"),
    ("SFT → RL Transition Gate", "KL divergence (step 1)", "verified", "exactly 0 before the first update (rehearsal)"),
    ("SFT → RL Transition Gate", "Batch invariance", "verified", "by construction: micro-batch 1, each row scored alone and in the same order in old/new/ref (first-update ratio exactly 1; on 8 GPUs, B5's first calibration update); micro-batch 2 is unsupported in Megatron RL (one-row packed forward; check_flags.py refuses it)"),
    ("SFT → RL Transition Gate", "Sampler–learner gap", "verified", "the baseline: 0.0133 nats/token on the rehearsal (fixed patch)"),
    ("SFT → RL Transition Gate", "Expert combine precision", "config", "answered from the code: the combine is a bf16 scatter-add (not fp32)"),
    ("Data Validation", "SHA-256", "verified", "pod_setup.sh on the pod"),
    ("Data Validation", "", "done", "the laptop checks of 2026-11-25 (notebook)"),
    ("Inference / Serving", "TTFT", "verified", "serve_bench.sh -> serving_report.py (rehearsal: batch 1 137 ms)"),
    ("Inference / Serving", "TPOT", "verified", "serving_report.py (rehearsal: 71.2 ms batch 1, 174.8 ms concurrent)"),
    ("Inference / Serving", "Tokens/sec/GPU", "verified", "serving_report.py: tokens/s / NPROC (run_meta.txt)"),
    ("Inference / Serving", "Tokens/sec", "verified", "serving_report.py (rehearsal: 24.1 tok/s concurrent)"),
    ("Inference / Serving", "KV cache bytes/token", "verified", "the engine's KV summary -> serving_report.py (rehearsal: 1,024 B, as predicted)"),
    ("Inference / Serving", "Batch capacity", "verified", "serving_report.py: min(max_requests, usable blocks / blocks per request)"),
    # Failure modes and thresholds: the monitor
    ("Failure Modes", "Catastrophic forgetting", "built", "lm_eval.sh: hold-out loss before SFT, after SFT, after GSPO"),
    ("Failure Modes", "RL update lost on save", "built", "eval_gspo on the saved weights vs eval_sft; the restart test"),
    ("Failure Modes", "", "built", "run_monitor.py (each symptom is one of its checks)"),
    ("Key Thresholds", "", "built", "run_monitor.py (each condition is one of its checks)"),
    ("Corrections from the Review", "", "claim", "a guard for the write-up"),
]


def reference_rows(path: Path) -> list[tuple[str, str]]:
    """(section, row name) for every row of every code block, in order. Sections are 'H2 / H3'."""
    rows, h2, h3, in_block = [], "", "", False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            h2, h3 = line[3:].strip(), ""
        elif line.startswith("### "):
            h3 = line[4:].strip()
        elif line.startswith("```"):
            in_block = not in_block
        elif in_block and line.strip() and not set(line.strip()) <= set("─-="):
            section = f"{h2} / {h3}" if h3 else h2
            numbered = re.match(r"\s*(\d+)\.\s+(.*)", line)
            floor = re.match(r"\s+([A-Za-z]+):\s+[\d.]+%", line)
            if numbered:
                rows.append((section, f"{numbered.group(1)}. {numbered.group(2).strip()}"))
            elif floor:
                rows.append((section, floor.group(1)))
            elif not line.startswith(" "):
                name = re.split(r"\s{2,}", line.strip())[0]
                if name not in HEADERS and not name.startswith(("Report any gain", "Step 2: Decision", "Where N=")):
                    rows.append((section, name))
    return rows


def classify(section: str, name: str) -> tuple[str, str]:
    for sec, prefix, status, producer in MAP:
        if sec.lower() in section.lower() and name.lower().startswith(prefix.lower()):
            return status, producer
    return "NO PRODUCER", ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--reference", type=Path, default=REFERENCE)
    ap.add_argument("--status", help="print only these statuses (comma-separated)")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    rows = [(s, n, *classify(s, n)) for s, n in reference_rows(args.reference)]
    want = set(args.status.split(",")) if args.status else None
    current = None
    for section, name, status, producer in rows:
        if want and status not in want:
            continue
        if section != current:
            print(f"\n## {section}")
            current = section
        print(f"  {status:11} {name[:58]:58} {producer}")
    counts = Counter(r[2] for r in rows)
    print("\n" + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])) + f"; total {len(rows)}")
    if args.json:
        args.json.write_text(json.dumps([dict(zip(("section", "row", "status", "producer"), r)) for r in rows],
                                        indent=1), encoding="utf-8")
    return 1 if counts.get("NO PRODUCER") else 0


if __name__ == "__main__":
    sys.exit(main())
