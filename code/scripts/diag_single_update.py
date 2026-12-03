"""Diagnostic: what does ONE GSPO update do to the model? (Throwaway copy in memory; saves nothing.)

Tests three hypotheses for the large change seen after a single update at LR 1e-6 (lab notebook, 08:15):
  H1 Adam's first step. With bias correction, step 1 is lr * g / (|g| + eps) ~ lr * sign(g): every weight with a
     gradient above ~1e-8 moves by the full learning rate, whatever the gradient's size.
     Measured: fraction of weights with |dw| / lr in [0.99, 1.01]; gradient L1 and L2 norms.
  H2 KL tail. Per token K3(x) = e^x - x - 1 with x = log(pi_before / pi_after). It is ~x^2/2 for small x but grows
     exponentially when a token's probability drops, so a few tokens can dominate the mean.
     Measured: quantiles of |d log p| per token and the share of the mean K3 from the top 1% of tokens.
  H3 bf16 rounding. The forward casts fp32 weights to bf16 (8 significant bits), so a tiny update changes a weight's
     bf16 value only if it crosses a rounding boundary, and then by a whole bf16 step.
     Measured: fraction of weights whose bf16 value changed; log-prob changes with a bf16 forward vs a pure fp32 forward.
Every learning rate starts from the same weights and the same rollout, so the results are directly comparable
(if the change is first-order, it scales linearly with the learning rate).

Usage (from MyModel/code):  ../.venv/bin/python -u scripts/diag_single_update.py --from_weight full_sft --lrs 1e-6 1e-7
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from fractions import Fraction
from pathlib import Path

import torch

CODE = Path(__file__).resolve().parents[1]
MINIMIND = CODE / "third_party" / "minimind"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(MINIMIND))

from rl.curriculum_data import TieredCurriculum  # noqa: E402
from rl.gspo import group_advantages, gspo_loss  # noqa: E402
from rl.minimind_gspo import load_tiers, token_logps  # noqa: E402
from rl.rewards import RewardConfig, score_response  # noqa: E402


def quantiles(x: torch.Tensor) -> str:
    x = x.float().flatten()
    if x.numel() > 2_000_000:  # torch.quantile has an input-size limit; a 2M random sample is plenty
        x = x[torch.randint(0, x.numel(), (2_000_000,), device=x.device)]
    q = torch.quantile(x, torch.tensor([0.5, 0.9, 0.99], device=x.device))
    return f"median {q[0]:.2e} | p90 {q[1]:.2e} | p99 {q[2]:.2e} | max {float(x.max()):.2e}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--from_weight", default="full_sft")
    p.add_argument("--lrs", type=float, nargs="+", default=[1e-6, 1e-7])
    p.add_argument("--max_gen_len", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_tries", type=int, default=30)
    args = p.parse_args()

    os.chdir(MINIMIND / "trainer")
    from model.model_minimind import MiniMindConfig
    from trainer.rollout_engine import create_rollout_engine
    from trainer.trainer_utils import init_model, setup_seed

    setup_seed(args.seed)
    device, G = "cuda", 8
    autocast_ctx = torch.autocast("cuda", dtype=torch.bfloat16)
    config = MiniMindConfig(hidden_size=768, num_hidden_layers=8, max_seq_len=512 + args.max_gen_len, use_moe=False)
    policy, tokenizer = init_model(config, args.from_weight, device=device)
    policy.eval()
    print("parameter dtype:", next(policy.parameters()).dtype)
    engine = create_rollout_engine(engine_type="torch", policy_model=policy, tokenizer=tokenizer, device=device,
                                   autocast_ctx=autocast_ctx, sglang_base_url="", sglang_model_path="", sglang_shared_path="")
    curriculum = TieredCurriculum(load_tiers(["warmup", "easy", "medium", "hard"]), start_tier="warmup")
    rng = random.Random(args.seed)
    reward_config = RewardConfig(max_tokens=args.max_gen_len, cache_tokens=args.max_gen_len // 4)

    # 1. One rollout in which at least one group has both right and wrong answers (otherwise there is no update).
    for attempt in range(1, args.max_tries + 1):
        items = curriculum.sample(4, rng)
        prompts = [tokenizer.apply_chat_template([{"role": "user", "content": it.question}], tokenize=False,
                                                 add_generation_prompt=True, open_thinking=False) for it in items]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False,
                        return_token_type_ids=False).to(device)
        with torch.no_grad():
            ro = engine.rollout(prompt_ids=enc["input_ids"], attention_mask=enc["attention_mask"], num_generations=G,
                                max_new_tokens=args.max_gen_len, temperature=0.8)
        outputs, completion_ids = ro.output_ids.to(device), ro.completion_ids.to(device)
        logp_pos = ro.prompt_lens.to(device).unsqueeze(1) - 1 + torch.arange(completion_ids.size(1), device=device).unsqueeze(0)
        full_mask = (outputs != tokenizer.pad_token_id).long()
        full_mask.scatter_(1, logp_pos + 1, ro.completion_mask.to(device, dtype=full_mask.dtype))
        pad_mask = ro.completion_mask.to(device).bool()
        is_eos = (completion_ids == tokenizer.eos_token_id) & pad_mask
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1) - 1, dtype=torch.long, device=device)
        has_eos = is_eos.any(dim=1)
        eos_idx[has_eos] = is_eos.int().argmax(dim=1)[has_eos]
        mask = ((torch.arange(is_eos.size(1), device=device).expand_as(is_eos) <= eos_idx.unsqueeze(1)) & pad_mask).float()
        lengths = mask.sum(dim=1).long().tolist()
        scores = [score_response(text, Fraction(items[i // G].answer), lengths[i], reward_config, answer_mode="last_number")
                  for i, text in enumerate(ro.completions)]
        rewards = torch.tensor([s.reward for s in scores], device=device)
        correct = torch.tensor([s.correct for s in scores], device=device)
        advantages, has_signal = group_advantages(rewards, correct, G)
        if bool(has_signal.any()):
            break
    else:
        print(f"no rollout with a learning signal in {args.max_tries} tries")
        return
    signal_groups = [g for g in range(4) if has_signal[g]]
    train_rows = torch.tensor([g * G + j for g in signal_groups for j in range(G)], device=device)
    other_rows = torch.tensor([g * G + j for g in range(4) if not has_signal[g] for j in range(G)], device=device)
    print(f"rollout found after {attempt} tries: groups with signal {len(signal_groups)}/4, "
          f"{int(correct.sum())} of {len(scores)} answers correct")
    row_sets = [("trained rows", train_rows)] + ([("other rows, not trained", other_rows)] if len(other_rows) else [])

    def logps(rows: torch.Tensor, fp32: bool) -> torch.Tensor:
        with torch.no_grad():
            ctx = torch.autocast("cuda", enabled=False) if fp32 else autocast_ctx
            with ctx:
                return token_logps(policy, outputs[rows], full_mask[rows], logp_pos[rows])

    initial_state = {k: v.detach().clone() for k, v in policy.state_dict().items()}
    for lr in args.lrs:
        policy.load_state_dict(initial_state)
        before = {name: (logps(rows, False), logps(rows, True)) for name, rows in row_sets}
        params_before = [q.detach().clone() for q in policy.parameters()]
        optimizer = torch.optim.AdamW(policy.parameters(), lr=lr)
        with autocast_ctx:
            new_lp = token_logps(policy, outputs[train_rows], full_mask[train_rows], logp_pos[train_rows])
        loss, _ = gspo_loss(new_lp, before["trained rows"][0], advantages[train_rows], mask[train_rows],
                            ref_logp=before["trained rows"][0], beta=0.01)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grads = torch.cat([q.grad.detach().flatten() for q in policy.parameters() if q.grad is not None])
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()

        dw = torch.cat([(q.detach() - b).flatten() for q, b in zip(policy.parameters(), params_before)])
        rel = dw.abs() / lr
        full_step = float(((rel > 0.99) & (rel < 1.01)).float().mean())
        flips = torch.cat([(q.detach().to(torch.bfloat16) != b.to(torch.bfloat16)).flatten()
                           for q, b in zip(policy.parameters(), params_before)])
        print(f"\n=== one update at learning rate {lr:g} ===")
        print(f"H1  weights moved by the full lr (|dw|/lr in [0.99, 1.01]): {full_step:.1%} of {dw.numel():,}")
        print(f"    |dw|/lr: {quantiles(rel)}")
        print(f"    gradient: L1 {float(grads.abs().sum()):.3e} | L2 {float(grads.norm()):.3e} | "
              f"|g| > 1e-8: {float((grads.abs() > 1e-8).float().mean()):.1%}")
        print(f"H3  weights whose bf16 value changed: {float(flips.float().mean()):.3%} ({int(flips.sum()):,})")
        for name, rows in row_sets:
            m = mask[rows].bool()
            for label, fp32 in (("bf16 forward", False), ("fp32 forward", True)):
                b = before[name][1 if fp32 else 0]
                after = logps(rows, fp32)
                x = (b - after)[m]                       # log(pi_before / pi_after) per token
                k3 = torch.exp(x) - x - 1
                top_share = torch.topk(k3, max(1, k3.numel() // 100)).values.sum() / k3.sum().clamp(min=1e-12)
                dropped = float((x > 0).float().mean())
                print(f"H2  {name:<24} {label}: |d log p| {quantiles(x.abs())}")
                print(f"    {'':<24} K3 mean {float(k3.mean()):.3e} | median {float(k3.median()):.2e} | "
                      f"top-1% tokens' share of the mean {float(top_share):.0%} | tokens whose prob fell {dropped:.0%} | "
                      f"tokens {int(m.sum())}")


if __name__ == "__main__":
    main()
