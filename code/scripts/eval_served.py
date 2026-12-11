"""Evaluate a served model (any OpenAI-compatible completions server, such as vLLM) on one of the control run's test
sets, the way the run's own evaluation did (rl/control_env.yaml, the math500 agent):
- PocketRL's Qwen-Math prompt (rl.agent_core.prompt_for, mode qwen-math);
- 8 samples at temperature 1 with no top-k or top-p, plus one greedy answer, each allowed up to the run's sequence cap
  (3,584 tokens with the prompt) and stopped at <|im_end|> or <|endoftext|>;
- each answer scored with the run's boxed reward (rl.rewards.score_boxed): max_new_tokens 3,000, no zero for
  truncation, and an answer longer than 3,000 tokens read only up to its first 3,000 (as megatron_agent._score does).
Rows are written in the run's EVAL_RESULTS format (one JSON line per problem), so scripts/analyze_control.py eval
can compare them problem by problem with the run's own evaluation of the same weights.

Requests go out in parallel (--workers), so a batching server runs many at once. Grading happens in the main thread:
the grader's CPU-time guard uses signals, which only the main thread can receive.

Usage: python eval_served.py SERVER_URL MODEL_NAME TOKENIZER_DIR TEST_FILE OUT [--samples 8] [--workers 32]
                             [--seed 0] [--limit N]
  SERVER_URL: e.g. http://127.0.0.1:8000 (the /v1/completions endpoint is used)
  OUT:        the EVAL_RESULTS file to write (it must not exist); a summary goes to OUT + ".summary.json"
  --samples:  sampled answers per problem (default 8); 0 for greedy only
Needs transformers (the tokenizer) and the grader's packages (sympy, pylatexenc, math-verify).
"""
import argparse
import json
import math
import queue
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from rl.agent_core import prompt_for  # noqa: E402
from rl.curriculum_data import question_hash  # noqa: E402
from rl.rewards import score_boxed  # noqa: E402

SEQ_CAP = 3584           # the run's hard stop: prompt + answer
MAX_NEW_TOKENS = 3000    # the reward reads at most this many answer tokens
STOP_IDS = [151645, 151643]


def pass_at_k(n: int, c: int, k: int) -> float:
    """The unbiased estimate of pass@k from n samples with c correct."""
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def complete(url: str, body: dict) -> dict:
    req = urllib.request.Request(url + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("server_url")
    p.add_argument("model_name")
    p.add_argument("tokenizer_dir")
    p.add_argument("test_file", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    rows = [json.loads(line) for line in args.test_file.open(encoding="utf-8")]
    if args.limit:
        rows = rows[:args.limit]
    env = args.test_file.stem

    def fetch(i: int, row: dict):
        """(i, greedy choice, sampled choices, None), or (i, None, None, error): a failed request must not leave the
        main loop waiting for a result that never comes."""
        try:
            prompt = prompt_for(row["question"], "qwen-math")
            cap = SEQ_CAP - len(tok(prompt).input_ids)
            common = {"model": args.model_name, "prompt": prompt, "max_tokens": cap, "stop_token_ids": STOP_IDS,
                      "skip_special_tokens": True, "logprobs": 0}
            greedy = complete(args.server_url, {**common, "temperature": 0.0, "seed": args.seed})
            if args.samples == 0:   # greedy only (as the run's dev split): no sampled answers
                return i, greedy["choices"][0], [], None
            sampled = complete(args.server_url, {**common, "n": args.samples, "temperature": 1.0, "top_p": 1.0,
                                                 "top_k": -1, "seed": args.seed + 1 + i})
            return i, greedy["choices"][0], sampled["choices"], None
        except Exception as exc:  # reported in the summary; the problem is left out of the averages
            return i, None, None, f"{type(exc).__name__}: {exc}"

    def grade(choice: dict, gold) -> tuple:
        text = choice["text"]
        tokens = (choice.get("logprobs") or {}).get("tokens")
        num_tokens = len(tokens) if tokens is not None else len(tok(text, add_special_tokens=False).input_ids)
        if num_tokens > MAX_NEW_TOKENS:   # read only the first 3,000 tokens, as the run did
            text = tok.decode(tok(text, add_special_tokens=False).input_ids[:MAX_NEW_TOKENS])
        ended = choice.get("finish_reason") == "stop"
        score = score_boxed(text, gold, num_tokens, ended and num_tokens <= MAX_NEW_TOKENS, MAX_NEW_TOKENS, False)
        return score, num_tokens

    done: "queue.Queue" = queue.Queue()
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(rows):
            pool.submit(lambda i=i, row=row: done.put(fetch(i, row)))
        totals = {"problems": 0, "greedy_correct": 0, "sample_correct": 0, "samples": 0, "tokens": 0}
        failed = []
        with args.out.open("w", encoding="utf-8") as fh:
            for _ in range(len(rows)):
                i, greedy, samples, error = done.get()
                if error:
                    failed.append({"index": i, "error": error})
                    continue
                row = rows[i]
                g_score, g_tokens = grade(greedy, row["answer"])
                s_scores = [grade(c, row["answer"]) for c in samples]
                correct = [bool(s.correct) for s, _ in s_scores]
                n, c = len(correct), sum(correct)
                record = {"env": env, "problem_id": question_hash(row["question"]), "tier": row.get("tier"),
                          "greedy_correct": bool(g_score.correct), "greedy_format_ok": bool(g_score.format_ok),
                          "greedy_reward": g_score.reward, "greedy_tokens": g_tokens, "sample_correct": correct,
                          "pass_at": {str(k): pass_at_k(n, c, k) for k in range(1, n + 1)},
                          "greedy_response": greedy["text"]}
                fh.write(json.dumps(record) + "\n")
                totals["problems"] += 1
                totals["greedy_correct"] += int(g_score.correct)
                totals["sample_correct"] += c
                totals["samples"] += n
                totals["tokens"] += g_tokens + sum(t for _, t in s_scores)
                if totals["problems"] % 50 == 0:
                    print(f"{totals['problems']}/{len(rows)} problems, {time.time() - started:.0f} s", flush=True)
    seconds = time.time() - started
    graded = totals["problems"]
    summary = {"problems": graded, "greedy_accuracy": totals["greedy_correct"] / graded if graded else None,
               f"avg@{args.samples}": totals["sample_correct"] / totals["samples"] if totals["samples"] else None,
               "answer_tokens": totals["tokens"],
               "seconds": round(seconds, 1), "tokens_per_second": round(totals["tokens"] / seconds, 1),
               "server": args.server_url, "model": args.model_name, "seed": args.seed, "failed": failed}
    Path(str(args.out) + ".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
