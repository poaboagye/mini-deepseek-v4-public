"""Check the converted Qwen model token by token: the log-probabilities Megatron's engine gave the tokens it sampled
(eval.sh's RL_ROLLOUT_LOGPROBS, rollout_logprobs.jsonl) against Hugging Face's log-probabilities of the same tokens in
the same context (teacher forcing). The control run's step C7 (guide: control run).

Why this check: comparing greedy text (qwen_greedy_parity.py) fails on a base model whose greedy answers often start
at a near-tie, where bf16 rounding in Transformer Engine's kernels and Hugging Face's picks different tokens (11 of
20 openings agreed on the control pod, with long identical runs elsewhere, 2026-12-01). Log-probabilities of the same
tokens measure the two models' agreement directly: bf16 differences are hundredths of a nat; a wrong mapping
(heads, gate and up, vocabulary) gives differences of whole nats.

Thresholds (fixed before the first run): PASS when the mean |difference| per token is at most 0.05 nats and at most
1% of tokens differ by more than 0.5.

Which tokens: the engine's own prompt and answer ids when the log-prob file has them (`prompt_ids`, `token_ids`).
Older files hold only the text; the answer is then re-tokenized, and an answer that re-tokenizes to the same count
of different ids is compared token for token against the wrong tokens (rare, but enough to fail the 1% limit).

Usage: python qwen_logprob_parity.py HF_DIR TOKENIZER_DIR ROLLOUTS ROLLOUT_LOGPROBS [--n 64] [--out parity.json]
  ROLLOUTS and ROLLOUT_LOGPROBS: the same run's rollouts.jsonl and rollout_logprobs.jsonl (written in the same
  order). Needs a GPU, torch and transformers.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from rl.agent_core import prompt_for  # noqa: E402

MEAN_MAX, BIG, BIG_SHARE_MAX = 0.05, 0.5, 0.01


def align(response_ids: list[int], logprobs: list[float], eos_id: int) -> list[int] | None:
    """The generated ids that the engine's log-probs belong to: the response's ids, plus the end token when the engine
    scored one more token than the text holds (the end token is not in the text). None when they cannot be aligned."""
    if len(logprobs) == len(response_ids):
        return response_ids
    if len(logprobs) == len(response_ids) + 1:
        return response_ids + [eos_id]
    return None


def compare(pairs: list[tuple[list[float], list[float]]]) -> dict:
    """Per-token differences between Megatron's and Hugging Face's log-probs, pooled over answers."""
    diffs = [abs(a - b) for megatron, hugging_face in pairs for a, b in zip(megatron, hugging_face)]
    if not diffs:
        return {"tokens": 0, "verdict": "FAIL"}
    xs = [a for m, _ in pairs for a in m]
    ys = [b for _, h in pairs for b in h]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sx, sy = math.sqrt(sum((x - mx) ** 2 for x in xs)), math.sqrt(sum((y - my) ** 2 for y in ys))
    ordered = sorted(diffs)
    report = {"answers": len(pairs), "tokens": len(diffs), "mean_abs_diff": sum(diffs) / len(diffs),
              "p99_abs_diff": ordered[min(len(ordered) - 1, int(0.99 * len(ordered)))], "max_abs_diff": ordered[-1],
              "share_over_0.5": sum(d > BIG for d in diffs) / len(diffs),
              "pearson": cov / (sx * sy) if sx and sy else float("nan")}
    report["verdict"] = ("PASS" if report["mean_abs_diff"] <= MEAN_MAX and report["share_over_0.5"] <= BIG_SHARE_MAX
                         else "FAIL")
    return report


def hugging_face_logprobs(model, prompt_ids: list[int], generated: list[int]) -> list[float]:
    import torch

    ids = torch.tensor([prompt_ids + generated], device="cuda")
    with torch.no_grad():
        logits = model(ids).logits[0, len(prompt_ids) - 1:-1].float()
    lp = torch.log_softmax(logits, dim=-1)
    return lp.gather(1, torch.tensor(generated, device="cuda").unsqueeze(1)).squeeze(1).tolist()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("hf_dir")
    p.add_argument("tokenizer_dir")
    p.add_argument("rollouts", type=Path)
    p.add_argument("rollout_logprobs", type=Path)
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    model = AutoModelForCausalLM.from_pretrained(args.hf_dir, dtype=torch.bfloat16).cuda().eval()
    rows = [json.loads(line) for line in args.rollouts.open(encoding="utf-8")]
    lps = [json.loads(line) for line in args.rollout_logprobs.open(encoding="utf-8")]
    pairs, skipped = [], 0
    for row, lp in zip(rows, lps):
        if (row["step"], row["group"], row["problem_id"]) != (lp["step"], lp["group"], lp["problem_id"]):
            raise ValueError("rollouts and log-probs are not in the same order")
        if "token_ids" in lp and "prompt_ids" in lp:        # the engine's own ids: exact
            prompt_ids, generated = lp["prompt_ids"], lp["token_ids"]
            if len(generated) != len(lp["logprobs"]):
                skipped += 1
                continue
        else:                                               # an older file: re-tokenize the text
            generated = align(tok(row["response"], add_special_tokens=False).input_ids, lp["logprobs"],
                              tok.eos_token_id)
            if generated is None:
                skipped += 1
                continue
            prompt_ids = tok(prompt_for(row["question"], "qwen-math")).input_ids
        pairs.append((lp["logprobs"], hugging_face_logprobs(model, prompt_ids, generated)))
        if len(pairs) == args.n:
            break
    report = {**compare(pairs), "skipped_unaligned": skipped}
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
