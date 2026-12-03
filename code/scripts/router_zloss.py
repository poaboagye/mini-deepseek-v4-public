"""Router z-loss from a routing trace's saved logits (metrics reference, MoE-specific: "Router z-loss ... should stay
bounded"). We train without --moe-z-loss-coeff, so Megatron logs none; the trace (--moe-routing-trace-capture-logits,
RUNBOOK B4 and B5) keeps the router logits of its first iterations, which give the value it would have had:
z = mean over tokens of logsumexp(logits)^2 (ST-MoE's router z-loss, before its coefficient). Also the mean and max
logit, per layer and trace step.

The logits are read with the handbook gist's own reader (router_watch.load_logits: bf16 sidecars, so values are
approximate, as its docstring says).

Usage: python -I router_zloss.py GIST_DIR TRACE_DIR --num-experts 64 [--json OUT]
"""

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path


def logsumexp(values: list[float]) -> float:
    m = max(values)
    return m + math.log(sum(math.exp(v - m) for v in values))


def z_stats(token_logits: list[list[float]]) -> dict:
    """Per-token logsumexp squared, averaged; and the logits' mean and max."""
    lse = [logsumexp(row) for row in token_logits]
    flat = [v for row in token_logits for v in row]
    return {"tokens": len(token_logits), "z_loss": sum(x * x for x in lse) / len(lse),
            "logsumexp_mean": sum(lse) / len(lse), "logit_mean": sum(flat) / len(flat), "logit_max": max(flat)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("gist_dir", type=Path)
    ap.add_argument("trace_dir", type=Path)
    ap.add_argument("--num-experts", type=int, required=True)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    sys.path.insert(0, str(args.gist_dir))
    import router_watch  # the gist's reader

    per = defaultdict(list)
    for path in sorted(args.trace_dir.glob("router_trace_rank*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if "logit_offset" not in record:
                continue
            logits = router_watch.load_logits(record, args.trace_dir, args.num_experts)
            per[(record.get("step"), record.get("layer"))].extend(logits)
    if not per:
        print(f"no logits in {args.trace_dir} (trace without --moe-routing-trace-capture-logits?)", file=sys.stderr)
        return 1
    rows = [{"step": s, "layer": l, **z_stats(v)} for (s, l), v in sorted(per.items(), key=lambda kv: (kv[0][0] or 0, kv[0][1] or 0))]
    for r in rows:
        print(json.dumps(r))
    if args.json:
        args.json.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
