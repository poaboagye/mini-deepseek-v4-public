"""Check the converted Qwen model end to end: Megatron's greedy answers (eval.sh's per-problem EVAL_RESULTS on the
converted base checkpoint) against Hugging Face's own greedy answers to the same prompts (the control run, Ideas
Backlog row 33; RUNBOOK part C).

A conversion error (a wrong head order, a swapped gate and up, a shifted vocabulary) turns the text into nonsense
within a few tokens, so the opening characters of greedy answers are a sensitive test. Both sides decode greedily in
bf16, but Transformer Engine's kernels and Hugging Face's differ in rounding, which can flip a near-tie token and
part two correct answers later on. So the check asks most answers, not all, to agree on their opening.

Usage: python qwen_greedy_parity.py HF_DIR TOKENIZER_DIR EVAL_RESULTS CONTROL_DIR [--set math500] [--n 20]
           [--chars 200] [--max-new-tokens 256] [--min-share 0.8] [--out parity.json]
  The problems: the first n of the set in the held-out agent's order (by question hash) that EVAL_RESULTS holds.
  Exit 0 when at least min-share of them agree on their first `chars` characters (or on all of the shorter answer).
Needs a GPU, torch and transformers (Hugging Face's side runs here).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from rl.agent_core import prompt_for  # noqa: E402
from rl.curriculum_data import question_hash  # noqa: E402

SPECIAL = re.compile(r"<\|(?:endoftext|im_end|im_start)\|>")


def normalize(text: str) -> str:
    """Special-token text removed and whitespace collapsed: the two sides may decode those differently."""
    return " ".join(SPECIAL.sub(" ", text or "").split())


def common_prefix(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def compare(megatron: dict[str, str], hugging_face: dict[str, str], chars: int) -> dict:
    """Per problem, the common opening of the two normalized answers; agree = it reaches `chars` characters, or the
    whole of the shorter answer."""
    rows = []
    for pid, text in megatron.items():
        a, b = normalize(text), normalize(hugging_face[pid])
        prefix = common_prefix(a, b)
        rows.append({"problem_id": pid, "common_prefix": prefix,
                     "agree": prefix >= min(chars, len(a), len(b)), "megatron": a[:chars], "hugging_face": b[:chars]})
    share = sum(r["agree"] for r in rows) / len(rows) if rows else 0.0
    return {"problems": len(rows), "agree": sum(r["agree"] for r in rows), "share": share, "rows": rows}


def select(control_rows: list[dict], results: list[dict], set_name: str, n: int) -> list[tuple[str, str, str]]:
    """(problem_id, question, Megatron's greedy answer) for the first n problems in the agent's order (by question
    hash, HeldOutTestAgent) that EVAL_RESULTS holds for set_name."""
    greedy = {r["problem_id"]: r.get("greedy_response") for r in results if r.get("env") == set_name}
    ordered = sorted(control_rows, key=lambda r: question_hash(r["question"]))
    picked = []
    for row in ordered:
        pid = question_hash(row["question"])
        if greedy.get(pid) is not None:
            picked.append((pid, row["question"], greedy[pid]))
        if len(picked) == n:
            break
    return picked


def hugging_face_greedy(hf_dir: str, tokenizer_dir: str, questions: list[str], max_new_tokens: int) -> list[str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    model = AutoModelForCausalLM.from_pretrained(hf_dir, torch_dtype=torch.bfloat16).cuda().eval()
    out = []
    for q in questions:  # one at a time: no padding to differ from Megatron's
        ids = tok(prompt_for(q, "qwen-math"), return_tensors="pt").input_ids.cuda()
        with torch.no_grad():
            gen = model.generate(ids, do_sample=False, max_new_tokens=max_new_tokens,
                                 eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
        out.append(tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True))
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("hf_dir")
    p.add_argument("tokenizer_dir")
    p.add_argument("eval_results", type=Path)
    p.add_argument("control_dir", type=Path)
    p.add_argument("--set", default="math500")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--chars", type=int, default=200)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--min-share", type=float, default=0.8)
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    control = [json.loads(line) for line in (args.control_dir / f"{args.set}.jsonl").open(encoding="utf-8")]
    results = [json.loads(line) for line in args.eval_results.open(encoding="utf-8") if line.strip()]
    picked = select(control, results, args.set, args.n)
    if not picked:
        print(f"no {args.set} problem of {args.control_dir} is in {args.eval_results}")
        return 2
    answers = hugging_face_greedy(args.hf_dir, args.tokenizer_dir, [q for _, q, _ in picked], args.max_new_tokens)
    report = compare({pid: text for pid, _, text in picked}, dict(zip([pid for pid, _, _ in picked], answers)),
                     args.chars)
    report["verdict"] = "PASS" if report["share"] >= args.min_share else "FAIL"
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{report['verdict']}: {report['agree']} of {report['problems']} greedy answers agree on their first "
          f"{args.chars} characters (needed {args.min_share:.0%})")
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
