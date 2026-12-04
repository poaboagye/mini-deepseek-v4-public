"""GSPO on MiniMind with our rule-based reward and tiered curriculum (Phase 0, Day 1 learning run).

Replaces MiniMind's InternLM2-1.8B reward model and its GRPO/CISPO loss with our tested pieces:
  rl.rewards            rule-based reward (answer_mode "last_number": MiniMind was not trained on our <answer> tags)
  rl.curriculum_data    tiered curriculum from the repository rootdata/curriculum/*.jsonl (start on 'warmup' or 'easy')
  rl.gspo               sequence-level ratio, clip 3e-4 / 4e-4, K3 KL, all-right / all-wrong groups skipped
Each rollout batch is split into --mini_batches updates, so after the first one the ratio differs from 1 and
clipping can act. Old log-probs are recomputed with the training forward; the gap to the rollout engine's
log-probs is logged as a mismatch measurement.

Rollout engine (--engine): 'minimind' (default) is MiniMind's engine, kept so older run scripts reproduce; its
"gap" (rollout_vs_train_logp_gap) compares two full forward passes, a re-scoring gap, not the sampler's. 'ours'
(rl/rollout.py, step 2) samples with explicit settings and records the sampled distribution's log-probs; each step
then logs `sampler_learner` (the trainer's fp32 scoring against the generation forward, on the tokens trained on)
and `off_policy` (the plain policy at generation against the distribution sampled; zero at temperature 1 without
truncation), plus `suspended_seconds`. Which distribution the objective uses: GSPO's ratio takes the trainer's fp32
scoring as pi_old and treats the samples as drawn from it; with temperature 1, no truncation and fp32 generation
that holds up to the measured sampler-learner gap, and no importance-sampling correction is applied (step-2 plan,
E4).

Monitoring (the project's metrics reference, Stage 3; its public form is the site's metrics glossary; helpers in rl/metrics.py):
  - first log line: run header (git commit, source hashes, args, policy == reference check, bf16-tie share);
  - each step: rewards, group breakdown, per-mini-batch ratio / clipping / KL / gradient norm, sampler-learner
    mismatch, response lengths, timing, throughput, memory per phase, and threshold alerts;
  - "probe" lines: drift from the reference on step 1's rollout (fixed inputs) at fixed update counts;
  - one "gate" line: batch-invariance check (same rows scored alone vs inside a larger batch);
  - "eval" lines: per-problem correct counts on the held-out set, sampled with a fixed seed while training's random
    state is saved and restored, so evaluations cannot change training (step 0 is evaluated twice as a seed check);
  - optional, at each evaluation: every held-out answer (--save_eval_answers, to logs/minimind_gspo_<tag>_eval_answers.jsonl)
    and the fp32 weights (--save_eval_weights, to out/<save_weight>_s<step>_<hidden>.pth). Both only read what the
    evaluation already produced, so a run with them matches the same run without them (scripts/run3_answers.sh checks).
None of this draws random numbers, so it cannot change training (checked by scripts/analyze_run2b.py).
Memory (item 13, lab notebook 2026-11-24): --free_grads and --grad_checkpoint (rl/memory.py) lower peak GPU memory and
leave the maths unchanged; both are off by default, so older run scripts reproduce. With --grad_checkpoint each step
logs `checkpointed_forwards` (8 per update), the proof that checkpointing ran. PYTORCH_CUDA_ALLOC_CONF and
PYTORCH_ALLOC_CONF (PyTorch 2.11 reads both), set by the caller, are recorded in the run header.
With --steps 0 the script only evaluates --from_weight (twice, at "step 0") and exits.

Run from code/:
  ../.venv/bin/python -u rl/minimind_gspo.py --from_weight full_sft_smoke --steps 20 --tag smoke
Logs: logs/minimind_gspo_<tag>.jsonl (one JSON line per step).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

import torch
import torch.nn.functional as F

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
MINIMIND = CODE / "third_party" / "minimind"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(MINIMIND))

from rl.curriculum_data import Item, TieredCurriculum  # noqa: E402
from rl.gspo import group_advantages, gspo_loss, k3_kl  # noqa: E402
from rl.metrics import (bf16_tie_fraction, clock_gap, completion_lengths, drift_stats, file_digests,  # noqa: E402
                        fp32_state_dict, group_counts, group_diversity, length_by_correctness, logp_gap_stats,
                        max_param_diff, mismatch_stats, quantiles, response_stats, sampled_token_nll, step_alerts)
from rl.answers import template as question_template  # noqa: E402
from rl.memory import checkpoint_calls, enable_block_checkpointing  # noqa: E402
from rl.rewards import RewardConfig, score_response  # noqa: E402
from rl.rollout import MINIMIND_EVAL, SamplingConfig, generate as generate_rollout  # noqa: E402


def load_tiers(names: list[str]) -> dict[str, list[Item]]:
    tiers = {}
    for name in names:
        with (ROOT / "data" / "curriculum" / f"{name}.jsonl").open(encoding="utf-8") as handle:
            tiers[name] = [Item(**json.loads(line)) for line in handle]
    return tiers


def sampling_configs(engine: str, temperature: float | None, top_k: int | None, top_p: float | None,
                     eval_temperature: float | None, eval_top_k: int | None,
                     eval_top_p: float | None) -> tuple[SamplingConfig, SamplingConfig]:
    """(training, evaluation) sampling settings from the command line, or ValueError (independent review of step 2,
    2026-11-24, F2 and F3: no silent defaults for the new engine).
      minimind  MiniMind's engine: top-k 50 and top-p 0.85 are fixed inside it and evaluation uses the training
                temperature (0.8 unless given), as before step 2; the other options are refused.
      ours      training settings must be given explicitly (the step-2 plan trains at 1.0 / 0 / 1.0); evaluation
                defaults to the unchanged protocol, 0.8 / 50 / 0.85 (plan E6), whatever the training settings."""
    if engine == "minimind":
        if any(v is not None for v in (top_k, top_p, eval_temperature, eval_top_k, eval_top_p)):
            raise ValueError("--top_k, --top_p and --eval_* need --engine ours (MiniMind's engine fixes top-k 50 and "
                             "top-p 0.85, and evaluates at --temperature)")
        t = 0.8 if temperature is None else temperature
        return SamplingConfig(t, 50, 0.85), SamplingConfig(t, 50, 0.85)
    if engine != "ours":
        raise ValueError(f"unknown engine {engine!r}")
    if temperature is None or top_k is None or top_p is None:
        raise ValueError("--engine ours needs --temperature, --top_k and --top_p given explicitly "
                         "(on-policy training: --temperature 1 --top_k 0 --top_p 1)")
    ev = MINIMIND_EVAL
    return (SamplingConfig(temperature, top_k, top_p),
            SamplingConfig(ev.temperature if eval_temperature is None else eval_temperature,
                           ev.top_k if eval_top_k is None else eval_top_k,
                           ev.top_p if eval_top_p is None else eval_top_p))


def withhold_template(tiers: dict[str, list[Item]], shape: str) -> tuple[dict[str, list[Item]], dict[str, int]]:
    """The training tiers without one question type, and how many questions each tier lost (step-3 plan, arm W).

    A question's type is the question with every number replaced by N (rl.answers.template, the same rule as the
    per-type tables), e.g. "What is N times N?". Applied after the held-out split, so the held-out set keeps every
    type. A type that matches nothing raises ValueError: a typo would otherwise silently train on everything."""
    kept, removed = {}, {}
    for name, items in tiers.items():
        kept[name] = [it for it in items if question_template(it.question, width=10_000) != shape]
        removed[name] = len(items) - len(kept[name])
    if not sum(removed.values()):
        raise ValueError(f"no training question has the type {shape!r}")
    return kept, removed


def split_training_tiers(tiers: dict[str, list[Item]], eval_n: int, withhold: str = ""
                         ) -> tuple[list[Item], dict[str, list[Item]], dict[str, int]]:
    """(held-out items, training tiers, questions withheld per tier).

    The held-out set is the first eval_n warm-up problems after a fixed shuffle (seed 1234, independent of --seed);
    eval_n 0 means no held-out set (evaluation off), so training keeps every problem. Only then is a withheld type
    removed, from training alone, so every arm evaluates the same held-out set (step-3 plan; checked by K2)."""
    tiers = dict(tiers)
    held_out: list[Item] = []
    if eval_n:
        warm = tiers["warmup"][:]
        random.Random(1234).shuffle(warm)
        held_out, tiers["warmup"] = warm[:eval_n], warm[eval_n:]
    withheld: dict[str, int] = {}
    if withhold:
        tiers, withheld = withhold_template(tiers, withhold)
    return held_out, tiers, withheld


def token_logps(model, outputs, full_mask, logp_pos):
    logits = model(outputs, attention_mask=full_mask).logits[:, :-1, :]
    return F.log_softmax(logits.float(), dim=-1).gather(2, outputs[:, 1:].unsqueeze(-1)).squeeze(-1).gather(1, logp_pos)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--from_weight", default="full_sft_smoke")
    p.add_argument("--hidden_size", type=int, default=768)
    p.add_argument("--num_hidden_layers", type=int, default=8)
    p.add_argument("--use_moe", type=int, default=0)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=4, help="prompts per step")
    p.add_argument("--num_generations", type=int, default=8, help="G, responses per prompt")
    p.add_argument("--mini_batches", type=int, default=4)
    p.add_argument("--max_gen_len", type=int, default=256)
    p.add_argument("--temperature", type=float, default=None,
                   help="training sampling temperature. --engine minimind: default 0.8, and evaluation uses it too. "
                        "--engine ours: required")
    p.add_argument("--engine", default="minimind", choices=["minimind", "ours"],
                   help="rollout engine. 'minimind' (default, so older run scripts reproduce): MiniMind's engine, with "
                        "its generate defaults top-k 50 and top-p 0.85 implicit. 'ours' (rl/rollout.py, step 2): "
                        "sampling settings explicit, the sampled distribution's log-probs recorded, and the "
                        "sampler-learner mismatch measured every step (lab notebook 2026-11-24)")
    p.add_argument("--top_k", type=int, default=None, help="training top-k, 0 = off (--engine ours: required)")
    p.add_argument("--top_p", type=float, default=None, help="training top-p, 1.0 = off (--engine ours: required)")
    p.add_argument("--eval_temperature", type=float, default=None,
                   help="evaluation temperature (--engine ours only; default 0.8, the unchanged evaluation protocol)")
    p.add_argument("--eval_top_k", type=int, default=None, help="evaluation top-k (--engine ours only; default 50)")
    p.add_argument("--eval_top_p", type=float, default=None, help="evaluation top-p (--engine ours only; default 0.85)")
    p.add_argument("--withhold_template", default="",
                   help='leave one question type out of training, e.g. "What is N times N?" (numbers as N); the '
                        "held-out set keeps it (step 3, arm W)")
    p.add_argument("--learning_rate", type=float, default=1e-6)
    p.add_argument("--beta", type=float, default=0.01)
    p.add_argument("--eps_low", type=float, default=3e-4)
    p.add_argument("--eps_high", type=float, default=4e-4)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--start_tier", default="warmup", choices=["warmup", "easy", "medium", "hard"])
    p.add_argument("--adjust_every", type=int, default=50)
    p.add_argument("--answer_mode", default="last_number", choices=["last_number", "tags"])
    p.add_argument("--rollout_precision", default="fp32", choices=["fp32", "bf16"],
                   help="precision of generation. fp32 makes the sampler the same function as the fp32 scorer; with bf16 "
                        "they disagreed by 0.06-0.19 nats/token (lab notebook, 2026-11-23 08:55)")
    p.add_argument("--lr_warmup_updates", type=int, default=0, help="linear LR warm-up over this many optimizer updates")
    p.add_argument("--eval_every", type=int, default=0, help="held-out eval every N steps (0 = off); also at start and end")
    p.add_argument("--eval_n", type=int, default=200, help="held-out warm-up problems, removed from the training tier")
    p.add_argument("--eval_samples", type=int, default=4, help="samples per eval problem (accuracy = mean, a pass@1 estimate)")
    p.add_argument("--eval_seed", type=int, default=4321,
                   help="fixed sampling seed for every evaluation; training's random state is restored afterwards")
    p.add_argument("--logprob_precision", default="fp32", choices=["fp32", "bf16"],
                   help="precision of the old/new/reference log-prob forwards (generation stays bf16). bf16 is dominated "
                        "by rounding: MiniMind's fp16 checkpoints put 13%% of weights on exact bf16 ties, and any update "
                        "flips ~6.5%% of weights by a full bf16 step (logs/diag_single_update.txt, 2026-11-23)")
    p.add_argument("--save_eval_answers", action="store_true",
                   help="write every held-out answer at each evaluation to logs/minimind_gspo_<tag>_eval_answers.jsonl")
    p.add_argument("--save_eval_weights", action="store_true",
                   help="save fp32 weights at each evaluation after step 0 as out/<save_weight>_s<step>_<hidden>.pth")
    p.add_argument("--deterministic", default="off", choices=["off", "warn", "on"],
                   help="PyTorch deterministic algorithms. 'warn' runs and lists each kernel without a deterministic "
                        "version; 'on' makes a run bit-for-bit repeatable, or stops at such a kernel. A Run 3 replay "
                        "diverged at the 7th digit without it (lab notebook 2026-11-23 18:21)")
    p.add_argument("--free_grads", action="store_true",
                   help="drop the gradients right after every optimizer step, so none are held during a later "
                        "mini-batch's forward, the next rollout or an evaluation. Same maths: they are set to None "
                        "before every backward anyway (item 13)")
    p.add_argument("--grad_checkpoint", action="store_true",
                   help="recompute each MiniMind block in the backward pass instead of keeping its activations "
                        "(rl/memory.py); training forwards only. Same maths (item 13)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="run")
    p.add_argument("--save_weight", default="")
    args = p.parse_args()
    if (args.save_eval_answers or args.save_eval_weights) and not args.eval_every:
        p.error("--save_eval_answers and --save_eval_weights need --eval_every")
    if args.save_eval_weights and not args.save_weight:
        p.error("--save_eval_weights needs --save_weight (the file prefix)")
    try:
        train_sampling, eval_sampling = sampling_configs(args.engine, args.temperature, args.top_k, args.top_p,
                                                         args.eval_temperature, args.eval_top_k, args.eval_top_p)
    except ValueError as err:
        p.error(str(err))
    if args.engine == "minimind":
        args.temperature = train_sampling.temperature   # 0.8 unless given: the trainer's default before step 2
    if args.deterministic != "off":
        # cuBLAS reads this when its handle is created, at the first matmul, so it must be set before any GPU work.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=args.deterministic == "warn")

    os.chdir(MINIMIND / "trainer")  # MiniMind resolves ../model (tokenizer) and ../out (weights) from here
    from model.model_minimind import MiniMindConfig
    from trainer.rollout_engine import create_rollout_engine
    from trainer.trainer_utils import init_model, setup_seed

    setup_seed(args.seed)
    rng = random.Random(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    autocast_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else torch.autocast("cpu", enabled=False)
    lp_ctx = torch.autocast(device, enabled=False) if args.logprob_precision == "fp32" else autocast_ctx
    rollout_ctx = torch.autocast(device, enabled=False) if args.rollout_precision == "fp32" else autocast_ctx
    config = MiniMindConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers,
                            max_seq_len=512 + args.max_gen_len, use_moe=bool(args.use_moe))
    model, tokenizer = init_model(config, args.from_weight, device=device)
    ref_model, _ = init_model(config, args.from_weight, device=device)
    ref_model.eval().requires_grad_(False)
    checkpointed_blocks = enable_block_checkpointing(model) if args.grad_checkpoint else 0
    engine = create_rollout_engine(engine_type="torch", policy_model=model, tokenizer=tokenizer, device=device,
                                   autocast_ctx=rollout_ctx, sglang_base_url="", sglang_model_path="",
                                   sglang_shared_path="")
    engine.update_policy(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    tiers = load_tiers(["warmup", "easy", "medium", "hard"])
    try:
        eval_items, tiers, withheld = split_training_tiers(tiers, args.eval_n if args.eval_every else 0,
                                                           args.withhold_template)
    except ValueError as err:
        p.error(str(err))
    curriculum = TieredCurriculum(tiers, start_tier=args.start_tier)
    n_updates = 0

    def git(*cmd: str) -> str:
        try:
            return subprocess.run(["git", "-C", str(ROOT), *cmd], capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    sources = [CODE / "rl" / name for name in ("minimind_gspo.py", "gspo.py", "rewards.py", "curriculum_data.py", "metrics.py")]
    if args.engine == "ours":
        sources.append(CODE / "rl" / "rollout.py")
    if args.withhold_template:
        sources.append(CODE / "rl" / "answers.py")   # decides which training questions are withheld
    if args.grad_checkpoint:
        sources.append(CODE / "rl" / "memory.py")
    header = {"run_header": True, "tag": args.tag, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(args),
              "git_commit": git("rev-parse", "--short", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "--", "code")),
              "code_sha256": file_digests(sources), "torch": torch.__version__, "cuda": torch.version.cuda,
              "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
              "params": sum(p.numel() for p in model.parameters()),
              "policy_vs_ref_max_abs_diff": max_param_diff(model, ref_model),  # SFT -> RL gate: must be 0.0
              "bf16_tie_fraction": bf16_tie_fraction(model),
              "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
              "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
              "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
              "cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
              "alloc_conf": os.environ.get("PYTORCH_ALLOC_CONF")}  # PyTorch 2.11 reads both (review of item 13)
    if checkpointed_blocks:
        header["checkpointed_blocks"] = checkpointed_blocks
    if withheld:  # only for a run that withholds a question type
        header.update(withheld_template=args.withhold_template, withheld_counts=withheld)
    # An --engine minimind header differs from a pre-step-2 header only by the new keys in "args" (engine
    # "minimind", the sampling options None, withhold_template ""); the fields below are for the new engine only.
    if args.engine == "ours":
        header.update(engine="ours", train_sampling=train_sampling.as_dict(), eval_sampling=eval_sampling.as_dict(),
                      train_sampling_untransformed=train_sampling.untransformed)
        if not train_sampling.untransformed:
            print("WARNING: training samples are tempered or truncated, so they are not draws from the policy the GSPO "
                  "loss assumes (see the off_policy field of each step)", flush=True)

    def chat_prompt(question: str) -> str:
        return tokenizer.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                             add_generation_prompt=True, open_thinking=False)

    def evaluate() -> tuple[list[int], list[dict]]:
        """Per-problem correct counts on the held-out set (out of eval_samples each; their mean is a pass@1 estimate),
        and, with --save_eval_answers, every answer (otherwise an empty list).

        Sampling uses a fixed seed (--eval_seed), and training's random state is saved before and restored after, so an
        evaluation cannot change training, and every evaluation samples the same way (common random numbers): a
        before/after difference then reflects the weights, not sampling luck (lab notebook, 2026-11-23 15:37).
        """
        cpu_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state_all() if device == "cuda" else []
        torch.manual_seed(args.eval_seed)  # seeds the CPU and every CUDA generator; generation uses torch.multinomial
        model.eval()
        per_problem: list[int] = []
        answers: list[dict] = []
        for start in range(0, len(eval_items), 16):
            batch = eval_items[start:start + 16]
            enc_e = tokenizer([chat_prompt(it.question) for it in batch], return_tensors="pt", padding=True,
                              padding_side="left", add_special_tokens=False, return_token_type_ids=False).to(device)
            with torch.no_grad():
                if args.engine == "ours":
                    ro_e = generate_rollout(model, tokenizer, enc_e["input_ids"], enc_e["attention_mask"],
                                            args.eval_samples, args.max_gen_len, eval_sampling, autocast_ctx=rollout_ctx)
                else:
                    ro_e = engine.rollout(prompt_ids=enc_e["input_ids"], attention_mask=enc_e["attention_mask"],
                                          num_generations=args.eval_samples, max_new_tokens=args.max_gen_len,
                                          temperature=args.temperature)
            counts = [0] * len(batch)
            n_tokens = (completion_lengths(ro_e.completion_ids, ro_e.completion_mask, tokenizer.eos_token_id)
                        if args.save_eval_answers else None)
            for idx, text in enumerate(ro_e.completions):
                item = batch[idx // args.eval_samples]
                gold = Fraction(item.answer) if item.numeric else item.answer
                ok = score_response(text, gold, 0, reward_config, answer_mode=args.answer_mode).correct
                counts[idx // args.eval_samples] += int(ok)
                if n_tokens is not None:
                    answers.append({"problem": start + idx // args.eval_samples, "sample": idx % args.eval_samples,
                                    "question": item.question, "gold": item.answer, "numeric": item.numeric,
                                    "correct": bool(ok), "tokens": n_tokens[idx], "response": text})
            per_problem.extend(counts)
        torch.set_rng_state(cpu_state)
        if cuda_state:
            torch.cuda.set_rng_state_all(cuda_state)
        # Invariant: training's random state is exactly what it was before the evaluation.
        assert torch.equal(torch.get_rng_state(), cpu_state)
        assert all(torch.equal(a, b) for a, b in zip(torch.cuda.get_rng_state_all() if cuda_state else [], cuda_state))
        return per_problem, answers
    reward_config = RewardConfig(max_tokens=args.max_gen_len, cache_tokens=max(1, args.max_gen_len // 4))
    log_path = ROOT / "logs" / f"minimind_gspo_{args.tag}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    answers_path = ROOT / "logs" / f"minimind_gspo_{args.tag}_eval_answers.jsonl"
    if args.save_eval_answers:
        answers_path.write_text("", encoding="utf-8")  # start empty; each evaluation appends its answers
    G = args.num_generations

    with log_path.open("w", encoding="utf-8") as log:
        def log_eval(step: int) -> None:
            if not eval_items:
                return
            t_eval, gap_eval = time.time(), clock_gap()
            per_problem, answers = evaluate()
            record = {"eval_step": step,
                      "eval_accuracy": sum(per_problem) / max(len(per_problem) * args.eval_samples, 1),
                      "eval_problems": len(eval_items), "eval_samples": args.eval_samples, "eval_seed": args.eval_seed,
                      "eval_set_sha256": hashlib.sha256("\n".join(it.question for it in eval_items).encode()).hexdigest()[:16],
                      "eval_correct_per_problem": per_problem, "eval_seconds": round(time.time() - t_eval, 1)}
            if args.engine == "ours":  # evaluations run outside the per-step suspend measurement (review nit)
                record["eval_suspended_seconds"] = round(clock_gap() - gap_eval, 3) + 0.0
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(json.dumps(record), flush=True)
            if answers:
                with answers_path.open("a", encoding="utf-8") as handle:
                    for answer in answers:
                        handle.write(json.dumps({"eval_step": step, **answer}, ensure_ascii=False) + "\n")
            if args.save_eval_weights and step > 0:
                suffix = "_moe" if args.use_moe else ""
                path = MINIMIND / "out" / f"{args.save_weight}_s{step}_{args.hidden_size}{suffix}.pth"
                torch.save(fp32_state_dict(model), path)
                print("saved", path, flush=True)

        def write(record: dict) -> None:
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(json.dumps(record), flush=True)

        def sync() -> None:
            if device == "cuda":
                torch.cuda.synchronize()

        def take_peak() -> tuple[int, int]:
            """(allocated, reserved) peak MiB since the previous call; resets the counters."""
            if device != "cuda":
                return 0, 0
            peak = (round(torch.cuda.max_memory_allocated() / 2**20), round(torch.cuda.max_memory_reserved() / 2**20))
            torch.cuda.reset_peak_memory_stats()
            return peak

        def score_rows(net, rows_list: list[torch.Tensor]) -> torch.Tensor:
            """Log-probs of probe rows, scored in the given row groups (same groups every time = same kernels)."""
            with torch.no_grad(), lp_ctx:
                return torch.cat([token_logps(net, probe["outputs"][r], probe["full_mask"][r], probe["logp_pos"][r])
                                  for r in rows_list])

        def log_probe(at_step: int) -> float:
            """Drift from the reference on the fixed probe; returns the seconds it took."""
            t_p = time.time()
            stats = drift_stats(score_rows(model, probe["chunks"]), probe["ref"], probe["mask"], args.eps_low, args.eps_high)
            sync()
            seconds = time.time() - t_p
            write({"probe_updates": n_updates, "at_step": at_step, **{f"probe_{k}": v for k, v in stats.items()},
                   "probe_seconds": round(seconds, 2)})
            return seconds

        write(header)
        log_eval(0)
        log_eval(0)  # seed check: same weights and the same evaluation seed must give identical per-problem results
        probe: dict = {}
        probe_at = {0, 1, 2, 5, 10, 20, 40, 80, 160, 320, 640, 1280}
        early_gaps: list[float] = []
        grad_history: list[float] = []
        cumulative_peak = take_peak()[0]
        for step in range(1, args.steps + 1):
            cumulative_peak = max(cumulative_peak, take_peak()[0])
            t0, gap0 = time.time(), clock_gap()
            calls0 = checkpoint_calls(model)
            items = curriculum.sample(args.batch_size, rng)
            prompts = [tokenizer.apply_chat_template([{"role": "user", "content": item.question}], tokenize=False,
                                                     add_generation_prompt=True, open_thinking=False) for item in items]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, padding_side="left",
                            add_special_tokens=False, return_token_type_ids=False).to(device)
            model.eval()
            with torch.no_grad():
                if args.engine == "ours":
                    ro = generate_rollout(model, tokenizer, enc["input_ids"], enc["attention_mask"], G,
                                          args.max_gen_len, train_sampling, autocast_ctx=rollout_ctx,
                                          capture_experts=bool(args.use_moe))
                else:
                    ro = engine.rollout(prompt_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                                        num_generations=G, max_new_tokens=args.max_gen_len, temperature=args.temperature)
            t_rollout = time.time() - t0
            rollout_peak, rollout_reserved = take_peak()
            outputs, completion_ids = ro.output_ids.to(device), ro.completion_ids.to(device)
            prompt_lens = ro.prompt_lens.to(device)
            logp_pos = prompt_lens.unsqueeze(1) - 1 + torch.arange(completion_ids.size(1), device=device).unsqueeze(0)
            full_mask = (outputs != tokenizer.pad_token_id).long()
            full_mask.scatter_(1, logp_pos + 1, ro.completion_mask.to(device, dtype=full_mask.dtype))
            pad_mask = ro.completion_mask.to(device).bool()
            is_eos = (completion_ids == tokenizer.eos_token_id) & pad_mask
            eos_idx = torch.full((is_eos.size(0),), is_eos.size(1) - 1, dtype=torch.long, device=device)
            has_eos = is_eos.any(dim=1)
            eos_idx[has_eos] = is_eos.int().argmax(dim=1)[has_eos]
            mask = ((torch.arange(is_eos.size(1), device=device).expand_as(is_eos) <= eos_idx.unsqueeze(1)) & pad_mask).float()
            if args.engine == "ours":
                # The trainer's mask (up to and including the first end token) must be exactly the sampled tokens.
                if not torch.equal(mask.bool(), ro.sampled.to(device)):
                    raise RuntimeError("trainer mask differs from the tokens the engine sampled")
                off_policy = mismatch_stats(ro.logp_gen, ro.logq, ro.sampled, args.eps_low, args.eps_high)

            # Rewards: one gold answer per prompt, repeated for its G responses.
            lengths = mask.sum(dim=1).long().tolist()
            scores = []
            for idx, text in enumerate(ro.completions):
                item = items[idx // G]
                gold = Fraction(item.answer) if item.numeric else item.answer
                scores.append(score_response(text, gold, lengths[idx], reward_config, answer_mode=args.answer_mode))
            rewards = torch.tensor([s.reward for s in scores], device=device)
            correct = torch.tensor([s.correct for s in scores], device=device)
            advantages, has_signal = group_advantages(rewards, correct, G)

            probe_seconds = 0.0
            if step == 1:
                # Fixed probe for drift: step 1's rollout, sampled before any update, so by the reference policy. The same
                # seed and weights give the same rollout at every learning rate, so probe readings compare across runs.
                n_rows = outputs.size(0)
                probe.update(outputs=outputs, full_mask=full_mask, logp_pos=logp_pos, mask=mask,
                             chunks=[torch.arange(i, min(i + 16, n_rows), device=device) for i in range(0, n_rows, 16)])
                probe["ref"] = score_rows(ref_model, probe["chunks"])
                # SFT -> RL gate, batch invariance: the same rows scored alone and inside a 4x larger batch (bug 1, fp32).
                rows_batch = torch.arange(min(4 * G, n_rows), device=device)
                inside = score_rows(model, [rows_batch])[:G]
                alone = score_rows(model, [rows_batch[:G]])
                diff = (inside.double() - alone.double())[mask[:G].bool()].abs()
                write({"gate": "sft_to_rl", "at_step": 1, "batch_invariance_rows": G,
                       "batch_invariance_batch": int(rows_batch.numel()),
                       "batch_invariance_abs_mean": float(diff.mean()) if diff.numel() else None,
                       "batch_invariance_abs_max": float(diff.max()) if diff.numel() else None,
                       "groups_mixed_step1": int(has_signal.sum()), "groups_step1": int(has_signal.numel())})
                probe_seconds += log_probe(step)  # 0 updates: must be exactly 0

            # Old and reference log-probs are computed per mini-batch, on exactly the rows and tensor shapes that the
            # training forward uses. MiniMind chooses its attention kernel per batch (fused SDPA when no row is padded,
            # a manual fp32-softmax path otherwise), so the same response scored inside a different batch gets different
            # log-probs (measured 2026-11-23 with scripts/diag_gspo_ratio.py: mean 0.028 nats/token, 88% of sequences
            # outside the clip range). With matching layouts the first mini-batch's ratio is exactly 1 and the step-1 KL
            # exactly 0. All "old" log-probs are still computed before any update, so off-policy correction stays valid.
            stats_list, first_ratio_dev, first_kl, rollout_gap = [], None, None, None
            minibatches, k3_tokens, gap_stats, train_tokens = [], [], None, 0
            sampler_learner = None  # --engine ours: measured on the groups with signal (None when no group has one)
            score_seconds = update_seconds = 0.0
            if bool(has_signal.any()):
                t_s = time.time()
                model.eval()  # dropout is 0.0 in MiniMind; one mode for every forward keeps old/new/ref the same function
                groups = torch.nonzero(has_signal).flatten().tolist()
                rng.shuffle(groups)
                chunks = [c for c in (groups[i::args.mini_batches] for i in range(args.mini_batches)) if c]
                chunk_rows = [torch.tensor([g * G + j for g in c for j in range(G)], device=device) for c in chunks]
                with torch.no_grad(), lp_ctx:
                    old_chunks = [token_logps(model, outputs[r], full_mask[r], logp_pos[r]) for r in chunk_rows]
                    ref_chunks = [token_logps(ref_model, outputs[r], full_mask[r], logp_pos[r]) for r in chunk_rows]
                rows_all = torch.cat(chunk_rows)
                if args.engine == "ours":
                    # Sampler vs learner on the tokens trained on: the trainer's fp32 scoring (pi_old in the loss)
                    # against the generation forward's plain log-probs, same weights, before any update (E5).
                    sampler_learner = mismatch_stats(torch.cat(old_chunks), ro.logp_gen.to(device)[rows_all],
                                                     mask[rows_all], args.eps_low, args.eps_high)
                else:
                    # Rollout engine (scored on the full batch) vs our per-mini-batch scoring: the layout mismatch we avoid.
                    engine_logps = ro.per_token_logps.to(device).float()
                    gap_sum = sum(float(((o - engine_logps[r]) * mask[r]).abs().sum())
                                  for o, r in zip(old_chunks, chunk_rows))
                    rollout_gap = gap_sum / float(mask[rows_all].sum().clamp(min=1))
                    gap_stats = logp_gap_stats(torch.cat(old_chunks), engine_logps[rows_all], mask[rows_all])
                sync()
                score_seconds = time.time() - t_s
                t_u, probe_loop = time.time(), 0.0
                for k, (rows, old_lp, ref_lp) in enumerate(zip(chunk_rows, old_chunks, ref_chunks)):
                    with lp_ctx:
                        new_logps = token_logps(model, outputs[rows], full_mask[rows], logp_pos[rows])
                    loss, stats = gspo_loss(new_logps, old_lp, advantages[rows], mask[rows],
                                            eps_low=args.eps_low, eps_high=args.eps_high, ref_logp=ref_lp, beta=args.beta)
                    if k == 0:
                        first_ratio_dev = max(abs(stats.ratio_max - 1.0), abs(stats.ratio_min - 1.0))
                        first_kl = stats.kl
                    k3_tokens.append(k3_kl(new_logps.detach(), ref_lp)[mask[rows].bool()])
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip))  # pre-clip norm
                    if args.lr_warmup_updates:
                        for group in optimizer.param_groups:
                            group["lr"] = args.learning_rate * min(1.0, (n_updates + 1) / args.lr_warmup_updates)
                    optimizer.step()
                    if args.free_grads:
                        optimizer.zero_grad(set_to_none=True)  # item 13: no gradients held until the next backward
                    n_updates += 1
                    stats_list.append(stats)
                    tokens = int(mask[rows].sum())
                    train_tokens += tokens
                    minibatches.append({"k": k, "rows": int(rows.numel()), "tokens": tokens, "grad_norm": grad_norm,
                                        "lr": optimizer.param_groups[0]["lr"], **asdict(stats)})
                    if n_updates in probe_at:
                        probe_loop += log_probe(step)
                engine.update_policy(model)
                sync()
                update_seconds = time.time() - t_u - probe_loop
                probe_seconds += probe_loop

            train_peak, train_reserved = take_peak()
            cumulative_peak = max(cumulative_peak, rollout_peak, train_peak)
            solve_rate = float(correct.float().mean())
            curriculum.record(solve_rate)
            if step % args.adjust_every == 0:
                curriculum.adjust()
            mean = lambda key: (sum(getattr(s, key) for s in stats_list) / len(stats_list)) if stats_list else None
            record = {
                "step": step, "mix": {k: v for k, v in curriculum.mix().items() if v}, "solve_rate": solve_rate,
                "reward_mean": float(rewards.mean()), "groups_with_signal": int(has_signal.sum()),
                "groups": int(has_signal.numel()), "updates": len(stats_list),
                "clipped_token_fraction": mean("clipped_token_fraction"), "ratio_min": mean("ratio_min"),
                "ratio_max": mean("ratio_max"), "kl": mean("kl"), "loss": mean("loss"),
                "first_minibatch_ratio_dev": first_ratio_dev, "first_minibatch_kl": first_kl,
                "response_len_mean": sum(lengths) / len(lengths), "rollout_vs_train_logp_gap": rollout_gap,
                "seconds": round(time.time() - t0, 2), "rollout_seconds": round(t_rollout, 2),
                "peak_gpu_mib": cumulative_peak if device == "cuda" else None,
            }
            # Added monitoring (Metrics-and-Monitoring-Reference.md, Stage 3): read-only, after Run 2's fields.
            signal_rows = has_signal.repeat_interleave(G)
            any_signal = bool(signal_rows.any())
            kl_median, kl_p99 = quantiles(torch.cat(k3_tokens)) if k3_tokens else (None, None)
            norms = [mb["grad_norm"] for mb in minibatches]
            gen_tokens = sum(lengths)
            record.update({
                "n_updates": n_updates, "lr": optimizer.param_groups[0]["lr"],
                "reward_std": float(rewards.float().std(unbiased=False)),
                "advantage_mean": float(advantages[signal_rows].mean()) if any_signal else None,
                "advantage_abs_mean": float(advantages[signal_rows].abs().mean()) if any_signal else None,
                **group_counts(correct, G),
                **response_stats(ro.completions, lengths, has_eos.tolist(), [s.length_penalty for s in scores]),
                **length_by_correctness(lengths, correct.tolist(), G),
                "sampled_token_nll": sampled_token_nll((ro.logp_gen if args.engine == "ours" else ro.per_token_logps)
                                                       .to(device), mask),
                **group_diversity(ro.completions, G),
                "policy_objective": mean("policy_objective"),
                "clipped_sequence_fraction": mean("clipped_sequence_fraction"),
                "kl_token_median": kl_median, "kl_token_p99": kl_p99,
                "grad_norm_mean": sum(norms) / len(norms) if norms else None,
                "grad_norm_max": max(norms) if norms else None,
                "grad_clipped_fraction": sum(n > args.grad_clip for n in norms) / len(norms) if norms else None,
                "minibatches": minibatches,
                "rollout_gap_max": gap_stats["abs_max"] if gap_stats else None,
                "rollout_gap_k3": gap_stats["k3_mean"] if gap_stats else None,
                "rollout_gap_w_var": gap_stats["w_var"] if gap_stats else None,
                "curriculum_position": curriculum.position,
                "gen_tokens": gen_tokens, "prompt_tokens": int(enc["attention_mask"].sum()) * G,
                "gen_tokens_per_s": round(gen_tokens / max(t_rollout, 1e-9), 1), "train_tokens": train_tokens,
                "score_seconds": round(score_seconds, 2), "update_seconds": round(update_seconds, 2),
                "probe_seconds": round(probe_seconds, 2),
                "rollout_peak_mib": rollout_peak, "train_peak_mib": train_peak,
                "reserved_peak_mib": max(rollout_reserved, train_reserved),
            })
            if args.grad_checkpoint:  # item 13: proof that the training forwards were checkpointed (8 per update)
                record["checkpointed_forwards"] = checkpoint_calls(model) - calls0
            if args.engine == "ours":  # step-2 fields, only for the new engine (older logs keep their exact format)
                record.update(sampler_learner=sampler_learner, off_policy=off_policy,
                              suspended_seconds=round(clock_gap() - gap0, 3) + 0.0)  # + 0.0: no "-0.0" in logs
                # MoE: how often each expert was chosen, per layer, at the positions whose logits drew the sampled
                # tokens (the previous token, or the last prompt token for the first one).
                if ro.expert_ids is not None:
                    ids = ro.expert_ids.to(device)[mask.bool()].long()        # [tokens, layers, k]
                    record["expert_load"] = [torch.bincount(ids[:, layer].flatten(),
                                                            minlength=model.config.num_experts).tolist()
                                             for layer in range(ids.size(1))]
            early = sum(early_gaps) / len(early_gaps) if len(early_gaps) >= 10 else None
            record["alerts"] = step_alerts(record, early, grad_history)
            grad_history.extend(norms)
            gap_now = rollout_gap if rollout_gap is not None else (sampler_learner or {}).get("tok_abs_mean")
            if gap_now is not None and len(early_gaps) < 10:  # --engine ours: the sampler-learner gap (review F4)
                early_gaps.append(gap_now)
            write(record)
            if step == 1:
                print("sample:", json.dumps({"question": items[0].question, "gold": items[0].answer,
                                              "response": ro.completions[0][:300]}, ensure_ascii=False), flush=True)
            if args.eval_every and (step % args.eval_every == 0 or step == args.steps):
                log_eval(step)

    if args.save_weight:
        suffix = "_moe" if args.use_moe else ""
        path = MINIMIND / "out" / f"{args.save_weight}_{args.hidden_size}{suffix}.pth"
        torch.save(fp32_state_dict(model), path)  # fp32: an fp16 save rounds away most of a small-LR RL update
        print("saved", path, flush=True)


if __name__ == "__main__":
    main()
