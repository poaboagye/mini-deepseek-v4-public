"""The SFT -> RL gate's batch-invariance check (metrics reference; spec section 23, item 4): the same rows scored in two
different batch layouts must give identical log-probs (MiniMind's bug 1: a kernel choice that depended on the batch).

Two calibration runs (CALIBRATION=1 gspo.sh: the same SFT weights, rate and seed) differ only in the training
--micro-batch-size (1 and 2; RUNBOOK B5):
  1. their rollouts must be the same, since generation does not depend on the training micro-batch: the response
     hashes of step 1 in rollouts.jsonl, in order;
  2. then the trainer's per-answer statistics at the first update (iteration 0) must match: the sampler-learner gap
     |log p_train - log p_gen| (p_gen is the same in both runs) and the KL to the reference. The rows carry no
     sequence id, so they are compared as sorted lists of (tokens, gap, kl).
Verdict: identical (bitwise), within 1e-6, or different (with the largest differences).

Usage: python -I batch_invariance_check.py RUN_A RUN_B [--json OUT]
"""

import argparse
import json
import sys
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").split("\n") if l.strip()] if path.exists() else []


def first_update(run: Path) -> list[tuple]:
    rows = []
    for p in sorted((run / "seq_stats").glob("rank*.jsonl")):
        rows += read_jsonl(p)
    first = [r for r in rows if r.get("iteration") == min((r.get("iteration") for r in rows), default=None)]
    return sorted((r["tokens"], r.get("gap", 0.0), r["kl"]) for r in first)


def step1_hashes(run: Path) -> list[str]:
    return [r.get("response_sha1") for r in read_jsonl(run / "rollouts.jsonl") if r.get("step") == 1]


def compare(run_a: Path, run_b: Path) -> dict:
    ha, hb = step1_hashes(run_a), step1_hashes(run_b)
    a, b = first_update(run_a), first_update(run_b)
    out = {"rollouts": len(ha), "same_rollouts": bool(ha) and ha == hb, "answers": (len(a), len(b))}
    if len(a) != len(b) or not a:
        out["verdict"] = "not comparable: different numbers of answers at the first update"
        return out
    dg = max(abs(x[1] - y[1]) for x, y in zip(a, b))
    dk = max(abs(x[2] - y[2]) for x, y in zip(a, b))
    same_tokens = [x[0] for x in a] == [y[0] for y in b]
    out.update(max_gap_diff=dg, max_kl_diff=dk, same_token_counts=same_tokens)
    if not out["same_rollouts"]:
        out["verdict"] = "not comparable: the rollouts differ (generation not reproducible across the two runs)"
    elif dg == 0 and dk == 0:
        out["verdict"] = "identical (bitwise): batch-invariant"
    elif dg <= 1e-6 and dk <= 1e-6:
        out["verdict"] = "within 1e-6: batch-invariant to float tolerance"
    else:
        out["verdict"] = "different: log-probs depend on the batch layout (compare the kernels)"
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_a", type=Path)
    ap.add_argument("run_b", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    result = compare(args.run_a, args.run_b)
    print(json.dumps(result))
    print(result["verdict"])
    if args.json:
        args.json.write_text(json.dumps(result), encoding="utf-8")
    return 0 if result["verdict"].startswith(("identical", "within")) else 1


if __name__ == "__main__":
    sys.exit(main())
