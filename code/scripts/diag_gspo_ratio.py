"""Diagnostic: where do the GSPO ratio and KL deviations come from? (No training, no weight changes.)

Before any update, policy and reference have identical weights and old == new log-probs, so the sequence ratio
should be exactly 1 and the KL exactly 0. This script measures each comparison separately on one rollout:

  A  same model, same batch, called twice                  -> run-to-run determinism
  B  same rows computed in a sub-batch vs the full batch    -> batch-size (batch invariance) effect
  C  sub-batch in train() mode vs eval() mode               -> train/eval mode effect
  D  reference model vs policy (identical checkpoint)       -> are the two copies really identical?
  E  rollout engine's log-probs vs our recompute            -> generation vs training forward
  W  max |parameter difference| between policy and reference

Usage (from MyModel/code):  ../.venv/bin/python -u scripts/diag_gspo_ratio.py --from_weight full_sft
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

import torch

CODE = Path(__file__).resolve().parents[1]
MINIMIND = CODE / "third_party" / "minimind"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(MINIMIND))

from rl.minimind_gspo import load_tiers, token_logps  # noqa: E402
from rl.curriculum_data import TieredCurriculum  # noqa: E402


def compare(name: str, a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor, eps_high: float = 4e-4) -> None:
    diff = (a - b) * mask
    token_mean = float(diff.abs().sum() / mask.sum().clamp(min=1))
    token_max = float(diff.abs().max())
    seq_log_ratio = diff.sum(-1) / mask.sum(-1).clamp(min=1)
    ratio = torch.exp(seq_log_ratio)
    outside = float(((ratio > 1 + eps_high) | (ratio < 1 - eps_high)).float().mean())
    print(f"{name:<58} token |diff| mean {token_mean:.2e} max {token_max:.2e} | "
          f"seq ratio min {float(ratio.min()):.5f} max {float(ratio.max()):.5f} | outside clip range {outside:.0%}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--from_weight", default="full_sft")
    p.add_argument("--max_gen_len", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    os.chdir(MINIMIND / "trainer")
    from model.model_minimind import MiniMindConfig
    from trainer.rollout_engine import create_rollout_engine
    from trainer.trainer_utils import init_model, setup_seed

    setup_seed(args.seed)
    device = "cuda"
    autocast_ctx = torch.autocast("cuda", dtype=torch.bfloat16)
    config = MiniMindConfig(hidden_size=768, num_hidden_layers=8, max_seq_len=512 + args.max_gen_len, use_moe=False)
    policy, tokenizer = init_model(config, args.from_weight, device=device)
    ref, _ = init_model(config, args.from_weight, device=device)
    policy.eval()
    ref.eval()

    w_diff = max(float((p1.detach() - p2.detach()).abs().max()) for p1, p2 in zip(policy.parameters(), ref.parameters()))
    print(f"W  max |param difference| policy vs reference: {w_diff:.3e}")

    engine = create_rollout_engine(engine_type="torch", policy_model=policy, tokenizer=tokenizer, device=device,
                                   autocast_ctx=autocast_ctx, sglang_base_url="", sglang_model_path="", sglang_shared_path="")
    items = TieredCurriculum(load_tiers(["warmup", "easy", "medium", "hard"]), start_tier="warmup").sample(4, random.Random(args.seed))
    prompts = [tokenizer.apply_chat_template([{"role": "user", "content": it.question}], tokenize=False,
                                             add_generation_prompt=True, open_thinking=False) for it in items]
    enc = tokenizer(prompts, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False,
                    return_token_type_ids=False).to(device)
    with torch.no_grad():
        ro = engine.rollout(prompt_ids=enc["input_ids"], attention_mask=enc["attention_mask"], num_generations=8,
                            max_new_tokens=args.max_gen_len, temperature=0.8)
    outputs, completion_ids = ro.output_ids.to(device), ro.completion_ids.to(device)
    prompt_lens = ro.prompt_lens.to(device)
    logp_pos = prompt_lens.unsqueeze(1) - 1 + torch.arange(completion_ids.size(1), device=device).unsqueeze(0)
    full_mask = (outputs != tokenizer.pad_token_id).long()
    full_mask.scatter_(1, logp_pos + 1, ro.completion_mask.to(device, dtype=full_mask.dtype))
    mask = ro.completion_mask.to(device).float()
    rows = torch.arange(8, device=device)

    with torch.no_grad(), autocast_ctx:
        full = token_logps(policy, outputs, full_mask, logp_pos)
        full_again = token_logps(policy, outputs, full_mask, logp_pos)
        sub = token_logps(policy, outputs[rows], full_mask[rows], logp_pos[rows])
        reference = token_logps(ref, outputs, full_mask, logp_pos)
    policy.train()
    with torch.no_grad(), autocast_ctx:
        sub_train = token_logps(policy, outputs[rows], full_mask[rows], logp_pos[rows])
    policy.eval()

    print(f"rollout: {outputs.size(0)} responses, mean length {float(mask.sum(-1).mean()):.1f} tokens")
    compare("A  same batch twice (determinism)", full_again, full, mask)
    compare("B  sub-batch of 8 vs full batch of 32 (eval)", sub, full[rows], mask[rows])
    compare("C  sub-batch train() vs sub-batch eval()", sub_train, sub, mask[rows])
    compare("D  reference vs policy (same checkpoint)", reference, full, mask)
    compare("E  rollout engine log-probs vs our recompute", ro.per_token_logps.to(device).float(), full, mask)


if __name__ == "__main__":
    main()
