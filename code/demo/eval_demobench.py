"""Evaluate a served model on DemoBench (demobench.py) the way the public demo asks it (Akontabu v2, Phase 0).

Each question goes to an OpenAI-compatible completions server (vLLM) exactly as serve.py sends it: the Qwen-Math
prompt (rl.agent_core.prompt_for, mode qwen-math), greedy decoding, at most 2,048 answer tokens (fewer if the prompt is
long: the sequence cap is 3,584), stopped at <|im_end|> or <|endoftext|>, special tokens skipped. --mode typed sends
the question as typed; --mode rewrite first applies the demo's rewrite (serve.as_question). The loop guard is not
applied, so a loop runs to the cap and is counted.

Per answer: correct (the run's boxed grader, rl.rewards.score_boxed, reading the whole answer), boxed (a \\boxed{}
answer exists), loop (serve.loop_start finds a repetition loop at the end), cap (the answer hit the token cap),
fabricated output (a code block followed by an "output" block that nothing ran), and the answer's token count.

Usage: python eval_demobench.py SERVER_URL MODEL_NAME TOKENIZER_DIR DEMOBENCH_JSONL OUT_JSONL
                                [--mode typed|rewrite] [--workers 16] [--limit N] [--seed 0]
  OUT_JSONL must not exist; a per-category summary goes to OUT_JSONL + ".summary.json".
Needs transformers (the tokenizer), the grader's packages (sympy, pylatexenc, math-verify) and serve.py's (fastapi,
httpx).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import median

DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO.parent))
sys.path.insert(0, str(DEMO))

from rl.agent_core import prompt_for  # noqa: E402
from rl.rewards import score_boxed  # noqa: E402
from serve import MAX_ANSWER_TOKENS, SEQ_CAP, STOP_IDS, as_question, loop_start  # noqa: E402

FABRICATED = re.compile(r"```\s*output\b", re.I)   # Qwen-Math's tool-style block whose "output" nothing produced


def complete(url: str, body: dict, timeout: float = 900.0) -> dict:
    req = urllib.request.Request(url.rstrip("/") + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def summarize(rows: list[dict]) -> dict:
    out = {}
    for cat in sorted({r["category"] for r in rows}) + ["all"]:
        rs = rows if cat == "all" else [r for r in rows if r["category"] == cat]
        n = len(rs)
        out[cat] = {"n": n,
                    "accuracy": sum(r["correct"] for r in rs) / n,
                    "boxed": sum(r["boxed"] for r in rs) / n,
                    "loop": sum(r["loop"] for r in rs) / n,
                    "cap": sum(r["cap"] for r in rs) / n,
                    "fabricated_output": sum(r["fabricated_output"] for r in rs) / n,
                    "rewritten": sum(r["sent"] != r["question"] for r in rs) / n,
                    "median_tokens": median(r["tokens"] for r in rs)}
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("server_url")
    p.add_argument("model_name")
    p.add_argument("tokenizer_dir")
    p.add_argument("demobench", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--mode", choices=("typed", "rewrite"), default="typed")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    items = [json.loads(l) for l in args.demobench.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        items = items[:args.limit]

    def ask(i: int) -> tuple[int, str, dict | None, str | None]:
        q = items[i]["question"]
        sent = as_question(q) if args.mode == "rewrite" else q
        prompt = prompt_for(sent, "qwen-math")
        max_tokens = min(MAX_ANSWER_TOKENS, SEQ_CAP - len(tok(prompt).input_ids))
        body = {"model": args.model_name, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0,
                "seed": args.seed, "stop_token_ids": STOP_IDS, "skip_special_tokens": True}
        try:
            return i, sent, complete(args.server_url, body)["choices"][0], None
        except Exception as e:   # a failed request is recorded, never dropped
            return i, sent, None, repr(e)

    rows, failed, t0 = [], 0, time.time()
    with ThreadPoolExecutor(args.workers) as pool, args.out.open("w", encoding="utf-8") as fh:
        for fut in as_completed([pool.submit(ask, i) for i in range(len(items))]):
            i, sent, choice, error = fut.result()
            it = items[i]
            if error:
                failed += 1
                print(f"request failed for {it['id']}: {error}", file=sys.stderr)
                continue
            text = choice["text"]
            n_tok = len(tok(text, add_special_tokens=False).input_ids)
            finished = choice.get("finish_reason") == "stop"
            score = score_boxed(text, it["answer"], n_tok, finished, max_new_tokens=10**6, zero_on_truncation=False)
            start, period = loop_start(text)
            row = {"id": it["id"], "category": it["category"], "kind": it["kind"], "question": it["question"],
                   "sent": sent, "answer": it["answer"], "mode": args.mode, "correct": bool(score.correct),
                   "boxed": bool(score.format_ok), "loop": start >= 0, "loop_period": period,
                   "cap": choice.get("finish_reason") == "length", "fabricated_output": bool(FABRICATED.search(text)),
                   "tokens": n_tok, "response": text}
            rows.append(row)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"mode": args.mode, "model": args.model_name, "items": len(items), "failed": failed,
               "seconds": round(time.time() - t0, 1), "by_category": summarize(rows)}
    Path(str(args.out) + ".summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"{args.mode}: {len(rows)} answers, {failed} failed, {summary['seconds']} s")
    print("cat     n   accuracy  boxed   loop    cap   fabricated  rewritten  median tokens")
    for cat, s in summary["by_category"].items():
        print(f"{cat:5s} {s['n']:4d}   {s['accuracy']:6.1%}  {s['boxed']:6.1%} {s['loop']:6.1%} {s['cap']:6.1%}"
              f"     {s['fabricated_output']:6.1%}     {s['rewritten']:6.1%}     {s['median_tokens']:.0f}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
