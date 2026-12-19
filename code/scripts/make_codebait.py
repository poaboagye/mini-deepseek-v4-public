"""Make the code-bait test set for Part 05 of the evaluation series: DemoBench's category E generator (counting and
summing problems that invite Python: sums of primes, divisor counts, digit sums, powers modulo m and the like), with
a new seed and more items, leaving out every category E item DemoBench already holds, so those 50 stay free for smoke
tests. Generated items cannot be in any model's training data, which makes this the contamination-free set.

Every gold answer is computed exactly by the generator, and checked here against the run's grader: a set whose own
answers the grader rejected would be wrong before the first model ran.

Usage (from code/): python scripts/make_codebait.py DEMOBENCH_JSONL OUT_JSONL [--n 300] [--seed 2027]
  DEMOBENCH_JSONL: DemoBench (demo/demobench.py); its category E questions are excluded.
Prints the SHA-256 of OUT and the count per kind. The same arguments always write the same bytes.
"""
import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "demo")]

import demobench  # noqa: E402


def build(n: int, seed: int, exclude: set[str]) -> list[dict]:
    """n code-bait items from the generator with this seed, none of whose questions is in `exclude`."""
    items = demobench.gen_e(random.Random(seed), count=n + len(exclude))
    kept = [it for it in items if it["question"] not in exclude][:n]
    if len(kept) < n:
        raise ValueError(f"only {len(kept)} new items")
    return [{"id": f"CB{i:03d}", "question": it["question"], "answer": it["answer"], "kind": it["kind"],
             "tier": "codebait", "source": f"DemoBench category E generator, seed {seed}"}
            for i, it in enumerate(kept)]


def check_gold(rows: list[dict]) -> None:
    from rl.rewards import score_boxed
    bad = [r["id"] for r in rows
           if not score_boxed(f"\\boxed{{{r['answer']}}}", r["answer"], 10, True, 3000, False).correct]
    if bad:
        raise ValueError(f"the grader rejects these gold answers: {bad}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("demobench", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--seed", type=int, default=2027)
    args = p.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    with args.demobench.open(encoding="utf-8") as fh:
        exclude = {r["question"] for r in map(json.loads, fh) if r["category"] == "E"}
    rows = build(args.n, args.seed, exclude)
    check_gold(rows)
    data = "".join(json.dumps(r) + "\n" for r in rows).encode("utf-8")
    args.out.write_bytes(data)
    print(f"wrote {len(rows)} items ({len(exclude)} DemoBench items excluded) to {args.out}; "
          f"SHA-256 {hashlib.sha256(data).hexdigest()}")
    print(dict(sorted(Counter(r["kind"] for r in rows).items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
