"""The control run's step C7 against a served model: the log-probabilities Megatron's engine gave the tokens it sampled
(eval.sh's rollout_logprobs.jsonl) against the ones a running vLLM server gives the same tokens in the same context.
It is qwen_logprob_parity.py with the server in place of Hugging Face Transformers: the same answers, the same
alignment (align) and the same verdict (compare: PASS at a mean difference of at most 0.05 nats per token and at most
1% of tokens over 0.5). Use it to check that what the server runs, with its kernels, batching and cache settings, is
still the trained model.

The server must support vLLM's prompt_logprobs extension of /v1/completions (each prompt token's log-probability).

Usage: python served_logprob_parity.py SERVER_URL MODEL_NAME TOKENIZER_DIR ROLLOUTS ROLLOUT_LOGPROBS [--n 64]
                                       [--out parity.json]
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "scripts")]

import qwen_logprob_parity as qp  # noqa: E402  (align and compare, unchanged)
from rl.agent_core import prompt_for  # noqa: E402


def served_logprobs(url: str, model: str, prompt_ids: list[int], generated: list[int]) -> list[float]:
    """The server's log-probability of each generated token, scored as part of the prompt (teacher forcing)."""
    ids = prompt_ids + generated
    body = {"model": model, "prompt": ids, "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 0}
    req = urllib.request.Request(url + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        per_position = json.loads(r.read())["choices"][0]["prompt_logprobs"]
    out = []
    for pos in range(len(prompt_ids), len(ids)):
        entry = per_position[pos]
        value = entry.get(str(ids[pos]), entry.get(ids[pos]))
        out.append(value["logprob"] if isinstance(value, dict) else float(value))
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("server_url")
    p.add_argument("model_name")
    p.add_argument("tokenizer_dir")
    p.add_argument("rollouts", type=Path)
    p.add_argument("rollout_logprobs", type=Path)
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    rows = [json.loads(line) for line in args.rollouts.open(encoding="utf-8")]
    lps = [json.loads(line) for line in args.rollout_logprobs.open(encoding="utf-8")]
    pairs, skipped = [], 0
    for row, lp in zip(rows, lps):
        if (row["step"], row["group"], row["problem_id"]) != (lp["step"], lp["group"], lp["problem_id"]):
            raise ValueError("rollouts and log-probs are not in the same order")
        if "token_ids" in lp and "prompt_ids" in lp:
            prompt_ids, generated = lp["prompt_ids"], lp["token_ids"]
            if len(generated) != len(lp["logprobs"]):
                skipped += 1
                continue
        else:
            generated = qp.align(tok(row["response"], add_special_tokens=False).input_ids, lp["logprobs"],
                                 tok.eos_token_id)
            if generated is None:
                skipped += 1
                continue
            prompt_ids = tok(prompt_for(row["question"], "qwen-math")).input_ids
        pairs.append((lp["logprobs"], served_logprobs(args.server_url, args.model_name, prompt_ids, generated)))
        if len(pairs) == args.n:
            break
    report = {**qp.compare(pairs), "skipped_unaligned": skipped}
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
