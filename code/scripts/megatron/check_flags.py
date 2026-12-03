"""Check every Megatron launch script's arguments against the argument parser its program builds, on the CPU.

Each launch script is run with DRY_RUN=1, so it prints its arguments (and, on stderr, its entry point) instead of
starting anything. Scripts with stages are run once per stage. The arguments are then parsed with the parser the
entry point builds at d6316eb45 (Megatron's arguments, megatron.training.arguments.add_megatron_arguments, plus the
entry point's own):
  pretrain_gpt.py            + ModelOpt's (megatron/post_training/arguments.py), added when nvidia-modelopt is
                               installed, as on the pod for B6;
  train_rl.py                + the inference arguments (megatron/inference/utils.py, add_inference_args);
  ModelOpt's quantize.py     + its PTQ arguments (add_text_generate_ptq_args, read from the file: the file itself
                               imports nvidia-modelopt, which the laptop does not have);
  the inference examples     + the inference arguments (offline_inference.py also its own, read from the file).
The parser rejects unknown flags, wrong types and invalid choices. Flags given twice are reported, since argparse
silently keeps the last value. Nothing is trained and no GPU is used.

With --validate, each run's arguments also go through Megatron's validate_args (the cross-flag checks, at the
run's world size), and runs with a distillation teacher through ModelOpt's three refusals
(megatron/post_training/model_builder.py L484-492). Then the TransformerConfig is built from them, as the entry
points do before the model (megatron/training/argument_utils.py L452): its __post_init__ holds checks that
validate_args does not make (e.g. the MoE overlap's, transformer_config.py L3560-3604; the rehearsal's overlap arm
failed there on 2026-11-26 after this check had passed). Without Transformer Engine (the laptop),
--log-max-attention-logit (TE >= 2.9) and RoPE fusion are switched off for these checks; on the pod they stay on.

With --rehearsal, every run gets the 1 x H100 rehearsal's settings instead (RUNBOOK.md Part A): NPROC=1 and the
shrunk model in EXTRA_ARGS (the dense shrink for the dense baseline and the distillation students), plus the rows'
own variables. Flags given twice are then expected: EXTRA_ARGS overrides by coming last.

Usage: python -I check_flags.py [--validate] [--rehearsal] MEGATRON_PATH [SCRIPT ...]
       (default: every launch script here; common.sh, rl_common.sh and sft_common.sh are libraries)
"""

import argparse
import ast
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIBRARIES = ("common.sh", "rl_common.sh", "sft_common.sh")

# Stages of the scripts that have them, as the environment that selects each.
VARIANTS = {
    "gspo.sh": [{}, {"CALIBRATION": "1"}, {"CALIBRATION": "1", "CALIBRATION_SAVE": "1"}],
    "qat_4bit.sh": [{"QAT_STAGE": "ptq"}, {"QAT_STAGE": "qad"}, {"QAT_STAGE": "eval", "QAT_MODEL": "ptq"}],
    "distill.sh": [{"DISTILL_STAGE": s, "DISTILL_ARM": a}
                   for s, a in (("train", "ce"), ("train", "kd"), ("eval", "ce"), ("eval", "kd"), ("eval", "teacher"))],
    "serve_bench.sh": [{"SERVE_MODE": "concurrent"}, {"SERVE_MODE": "batch1"}],
    "eval.sh": [{}],  # EVAL_MODELOPT=1 is refused by eval.sh (rehearsal row 8, 2026-11-26)
}

DUMMY_ENV = dict(TOKENIZER_DIR="/tokenizer", DATA_DIR="/data", RUN_DIR="/run", WSD_DECAY_SAMPLES="126976",
                 PRETRAIN_CKPT="/pretrain-ckpt", SFT_DIR="/sft", SFT_CKPT="/sft-ckpt", CURRICULUM_DIR="/curriculum",
                 GSPO_LR="3e-7", EVAL_CKPT="/eval-ckpt", EVAL_CONFIG="/eval.yaml", EVAL_PROMPTS="200",
                 GSPO_CKPT="/gspo-ckpt", QAT_DIR="/qat", DISTILL_DIR="/distill", TEACHER_CKPT="/teacher-ckpt",
                 SERVE_CKPT="/serve-ckpt", SERVE_PROMPTS="/prompts.jsonl", LM_EVAL_CKPT="/lm-eval-ckpt", ROGUE_CKPT="/rogue-ckpt")


# The rehearsal's shrunk models (RUNBOOK.md Part A and row 23).
REHEARSAL_MOE = ("--num-layers 2 --hidden-size 512 --ffn-hidden-size 2048 --num-attention-heads 8 --num-query-groups 2 "
                 "--num-experts 8 --moe-ffn-hidden-size 256 --moe-router-topk 2 --expert-model-parallel-size 1 "
                 "--micro-batch-size 2 --global-batch-size 16")
REHEARSAL_DENSE = ("--num-layers 2 --hidden-size 512 --ffn-hidden-size 2048 --num-attention-heads 8 --num-query-groups 2 "
                   "--micro-batch-size 1 --global-batch-size 16")
# The RL scripts keep their own batch: GSPO's global batch is a quarter of a step's rollouts (4 updates per step), and
# its save and exit intervals are multiples of 4, so the rehearsal shrinks PROMPTS_PER_STEP instead.
REHEARSAL_MOE_RL = REHEARSAL_MOE.replace(" --micro-batch-size 2 --global-batch-size 16", "")


def rehearsal_env(script: Path, variant: dict) -> dict:
    """The rehearsal row's settings for one run: NPROC=1, the shrunk model, the row's own variables."""
    dense = script.name == "dense_baseline.sh" or (script.name == "distill.sh" and variant.get("DISTILL_ARM") in ("ce", "kd"))
    rl = script.name in ("gspo.sh", "eval.sh")
    env = {"NPROC": "1", "EXTRA_ARGS": REHEARSAL_DENSE if dense else REHEARSAL_MOE_RL if rl else REHEARSAL_MOE}
    if script.name == "gspo.sh":
        env.update(PROMPTS_PER_STEP="8")  # 64 rollouts, a global batch of 16: still 4 updates per step
    if script.name == "distill.sh":
        env.update(DISTILL_STEPS="1", TEACHER_CONFIG=str(HERE / "modelopt" / "teacher_moe_rehearsal.yaml"))
    if script.name == "qat_4bit.sh":
        env.update(QAD_SAMPLES="128", EXIT_MINS="5")
    if script.name == "serve_bench.sh":
        env.update(SERVE_REQUESTS="16", SERVE_TOKENS="32")
    return env


def script_args(script: Path, megatron_path: str, variant: dict,
                rehearsal: bool = False) -> tuple[str, int, list[str]]:
    # variant last, so it overrides a placeholder of DUMMY_ENV (a dict() of both refused a shared key)
    env = {**os.environ, "DRY_RUN": "1", "MEGATRON_PATH": megatron_path, "RUN_NAME": script.stem, **DUMMY_ENV,
           **variant}
    for key in ("EXTRA_ARGS", "NPROC"):
        env.pop(key, None)
    if rehearsal:
        env.update(rehearsal_env(script, variant))
    out = subprocess.run(["bash", str(script)], env=env, check=True, capture_output=True, text=True)
    meta = dict(line.split(": ", 1) for line in out.stderr.splitlines() if line.startswith(("entry: ", "nproc: ")))
    return meta["entry"], int(meta["nproc"]), [line for line in out.stdout.split("\n") if line != ""]


def function_from_file(path: Path, name: str, namespace: dict):
    """One top-level function from a Python file, without importing the file (it may import packages we lack)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def build_parser(entry: str) -> argparse.ArgumentParser:
    from megatron.inference.utils import add_inference_args
    from megatron.post_training.arguments import add_modelopt_args
    from megatron.training.arguments import add_megatron_arguments

    parser = add_megatron_arguments(argparse.ArgumentParser(allow_abbrev=False, exit_on_error=False))
    path = Path(entry)
    if path.name == "pretrain_gpt.py":
        return add_modelopt_args(parser)
    if path.name == "train_rl.py":  # our patch adds ModelOpt's arguments to the inference ones
        return add_modelopt_args(add_inference_args(parser))
    if path.name == "gpt_dynamic_inference.py":
        return add_inference_args(parser)
    if path.name == "quantize.py":
        return function_from_file(path, "add_text_generate_ptq_args", {"add_modelopt_args": add_modelopt_args})(parser)
    if path.name == "offline_inference.py":
        return function_from_file(path, "add_offline_inference_args",
                                  {"add_inference_args": add_inference_args, "ArgumentParser": argparse.ArgumentParser})(parser)
    raise ValueError(f"no parser known for entry point {entry}")


# The defaults each entry point hands Megatron's parse_and_validate_args.
ENTRY_DEFAULTS = {"pretrain_gpt.py": {"tokenizer_type": "GPT2BPETokenizer"},
                  "quantize.py": {"tokenizer_type": "HuggingFaceTokenizer", "no_load_rng": True, "no_load_optim": True}}


def validate(parsed: argparse.Namespace, entry: str, nproc: int) -> str:
    """Megatron's cross-flag checks at the run's world size, plus ModelOpt's refusals for distillation runs."""
    import contextlib
    import io
    import traceback

    from megatron.training.arguments import validate_args

    if getattr(parsed, "export_kd_teacher_load", None):
        refused = [why for bad, why in ((parsed.manual_gc, "--manual-gc"), (parsed.tp_comm_overlap, "--tp-comm-overlap"),
                                        (parsed.cross_entropy_fusion_impl == "te", "TE cross-entropy")) if bad]
        if refused:
            return "FAIL: ModelOpt distillation refuses " + ", ".join(refused)
    # Refusals that neither validate_args nor the TransformerConfig make, each found by the rehearsal (2026-11-26):
    if Path(entry).name == "train_rl.py" and parsed.check_for_spiky_loss:
        return ("FAIL: --check-for-spiky-loss in an RL run: train_rl.py L165-172 calls rerun_state_machine."
                "is_spiky_loss, which Megatron does not define (AttributeError at the first update)")
    if Path(entry).name == "train_rl.py" and parsed.micro_batch_size not in (None, 1):
        return (f"FAIL: --micro-batch-size {parsed.micro_batch_size} in an RL run: Megatron's RL forward holds one row. "
                "With packing off, get_logprobs and train_rl.py's forward_step describe the row as one packed (THD) "
                "sequence (rl_utils.py L1166-1189, train_rl.py L305-323), and validate_args asserts micro-batch 1 only "
                "with packing on (arguments.py L537-539); a second row stops in Transformer Engine's fused RoPE "
                "(\"expected 3D tensor\") after the first rollouts (the rehearsal's r_bi_2)")
    if (Path(entry).name == "train_rl.py" and (parsed.expert_model_parallel_size or 1) > 1
            and parsed.transformer_impl != "inference_optimized"
            and not parsed.moe_pad_experts_for_cuda_graph_inference):
        return (f"FAIL: an RL run with expert parallelism ({parsed.expert_model_parallel_size}) needs "
                "--moe-pad-experts-for-cuda-graph-inference: Megatron's RL inference always uses local CUDA graphs "
                "(megatron_rl_inference_mode sets cuda_graph_impl to local, rl_utils.py L3108-3109), and "
                "TextGenerationController asserts the padding with local graphs and expert parallelism unless "
                "--transformer-impl is inference_optimized (text_generation_controller.py L301-309; the 8 x H100 "
                "pod's before-SFT evaluation, 2026-11-26)")
    if Path(entry).name == "train_rl.py" and parsed.skip_train and parsed.log_max_attention_logit:
        return ("FAIL: --log-max-attention-logit in an inference-only RL run: there is no training forward, so the "
                "logit is None and training_log's add_scalar fails (training.py L3850)")
    if parsed.finetune and parsed.load and parsed.save and parsed.load == parsed.save:
        return ("FAIL: --finetune with --load = --save: a restart would load its own checkpoint at iteration 0 without "
                "the optimizer (use --pretrained-checkpoint for the first start; rehearsal row 7, 2026-11-26)")
    if parsed.load and (parsed.finetune or parsed.skip_train) and not parsed.exit_on_missing_checkpoint:
        return ("FAIL: a run that must load a checkpoint without --exit-on-missing-checkpoint: on a wrong path Megatron "
                "starts from random weights and exits 0 (the rehearsal's PTQ evaluation, 2026-11-26)")
    warm, decay = getattr(parsed, "lr_warmup_samples", 0) or 0, getattr(parsed, "lr_decay_samples", None)
    if decay and warm >= decay:
        return (f"FAIL: --lr-warmup-samples {warm} >= --lr-decay-samples {decay}: Megatron's scheduler asserts the "
                "warm-up is shorter (optimizer_param_scheduler.py; the rehearsal's QAD, 2026-11-26)")
    if Path(entry).name in ("pretrain_gpt.py", "train_rl.py") and parsed.lr is None:
        return ("FAIL: no --lr: Megatron builds the learning-rate scheduler even with --skip-train, and "
                "optimizer_param_scheduler.py L148 calls float(None)")
    os.environ.update(RANK="0", WORLD_SIZE=str(nproc), LOCAL_RANK="0")
    parsed.rank, parsed.world_size = 0, nproc
    try:
        import transformer_engine  # noqa: F401  (on the pod; the laptop has none)
        have_te = True
    except ImportError:
        have_te = False
    if not have_te:
        parsed.log_max_attention_logit = False  # needs TE >= 2.9.0; pod_setup.sh checks it on the pod
        parsed.apply_rope_fusion = False        # TE's fused RoPE; the pod has it
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            validate_args(parsed, dict(ENTRY_DEFAULTS.get(Path(entry).name, {})))
    except BaseException as err:  # every failure, including SystemExit and assertion errors
        message = traceback.format_exception_only(type(err), err)[-1].strip()[:300]
        if "TE >=" in message and not have_te:  # a TE version check: the laptop has none, the pod has 2.18
            return f"OK up to a Transformer Engine version check, which pod_setup.sh makes on the pod ({message})"
        return "FAIL: " + message
    steps = parsed.global_batch_size // (parsed.micro_batch_size * parsed.data_parallel_size) if parsed.global_batch_size else None
    from megatron.training.argument_utils import core_transformer_config_from_args
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            config = core_transformer_config_from_args(parsed)
    except BaseException as err:
        message = traceback.format_exception_only(type(err), err)[-1].strip()[:300]
        if not have_te and ("TE >=" in message or "ransformer" in message and "ngine" in message):
            return (f"OK (world {nproc}, data parallel {parsed.data_parallel_size}, micro-batches per step {steps}); "
                    f"TransformerConfig: up to a Transformer Engine check, made on the pod ({message})")
        return "FAIL: TransformerConfig: " + message
    return (f"OK (world {nproc}, data parallel {parsed.data_parallel_size}, micro-batches per step {steps}); "
            f"TransformerConfig built ({type(config).__name__})")


def repeated_flags(args: list[str]) -> list[str]:
    flags = Counter(a for a in args if a.startswith("--"))
    return sorted(f for f, n in flags.items() if n > 1)


def main() -> int:
    argv = sys.argv[1:]
    do_validate, rehearsal = "--validate" in argv, "--rehearsal" in argv
    argv = [a for a in argv if a not in ("--validate", "--rehearsal")]
    megatron_path = argv[0]
    scripts = [Path(s) for s in argv[1:]] or sorted(p for p in HERE.glob("*.sh") if p.name not in LIBRARIES)
    sys.path.insert(0, megatron_path)

    failures = 0
    for script in scripts:
        for variant in VARIANTS.get(script.name, [{}]):
            entry, nproc, args = script_args(script, megatron_path, variant, rehearsal)
            label = script.name + (f"[{','.join(f'{k}={v}' for k, v in variant.items())}]" if variant else "")
            try:
                parsed = build_parser(entry).parse_args(args)
                verdict = "OK"
            except (argparse.ArgumentError, SystemExit) as err:
                parsed, verdict = None, f"FAIL: {err}"
                failures += 1
            dups = repeated_flags(args)
            print(f"{label}: {verdict}; {sum(a.startswith('--') for a in args)} flags; entry {Path(entry).name}"
                  + (f"; given twice: {', '.join(dups)}" if dups and not rehearsal else ""))
            if parsed is not None:
                checks = {k: getattr(parsed, k, None) for k in (
                    "train_samples", "num_layers", "hidden_size", "num_experts", "moe_grouped_gemm",
                    "expert_model_parallel_size", "micro_batch_size", "global_batch_size", "clip_grad", "manual_gc",
                    "load", "save", "skip_train", "export_kd_teacher_load", "modelopt_enabled", "recipe")}
                print("   " + ", ".join(f"{k}={v}" for k, v in checks.items() if v not in (None, False)))
                if do_validate:
                    result = validate(parsed, entry, nproc)
                    failures += result.startswith("FAIL")
                    print(f"   validate_args: {result}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
