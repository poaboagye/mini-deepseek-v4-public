"""Apply the two rules fixed before the Part 05 pilot (50 MATH-500 problems, 16 samples each, setups A0 and A3) and
print the settings of the main run.

1. Samples per problem, K: the smallest of 8, 16 and 32 whose projected minimum detectable effect (80% power,
   two-sided alpha 0.05, 500 problems, paired by problem) is at most 2.5 points; 32 if none is.
     sigma_w^2 (each setup)= the mean over problems of p(1 - p) K_p / (K_p - 1), the within-problem variance
     sigma_delta^2          = s_d^2 - (sigma_w,A0^2 + sigma_w,A3^2) / K_p, the spread of the true effect, at least 0
     MDE(K)                 = 2.8016 * sqrt((sigma_delta^2 + (sigma_w,A0^2 + sigma_w,A3^2) / K) / 500)
   where p is a problem's share of correct samples, K_p the pilot's samples per problem, and s_d^2 the variance of
   the per-problem differences (A3 - A0).
2. State between code blocks: if more than 2% of the pilot's A3 code runs failed with a NameError, the main run uses
   --state cumulative; otherwise --state newest.

Usage: python scripts/agent_pilot_rule.py PILOT_A0.jsonl PILOT_A3.jsonl [--out RULES.json]
  The EVAL_RESULTS files of the pilot (scripts/eval_agent.py); A3's summary (PILOT_A3.jsonl.summary.json) gives the
  NameError count.
"""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path

Z = 2.8016            # z(0.975) + z(0.80)
N_MAIN = 500
MDE_TARGET = 0.025    # 2.5 points
K_CHOICES = (8, 16, 32)
NAME_ERROR_LIMIT = 0.02


def within(rates: list[float], k: int) -> float:
    return statistics.fmean(p * (1 - p) * k / (k - 1) for p in rates)


def k_rule(a0: dict[str, list[bool]], a3: dict[str, list[bool]]) -> dict:
    keys = sorted(set(a0) & set(a3))
    if len(keys) < 2:
        raise ValueError("need at least two problems in both setups")
    kp = {len(v) for v in list(a0.values()) + list(a3.values())}
    if len(kp) != 1 or min(kp) < 2:
        raise ValueError(f"every problem needs the same number of samples (at least 2), got {sorted(kp)}")
    kp = kp.pop()
    r0 = [sum(a0[k]) / kp for k in keys]
    r3 = [sum(a3[k]) / kp for k in keys]
    w0, w3 = within(r0, kp), within(r3, kp)
    s2d = statistics.variance([y - x for x, y in zip(r0, r3)])
    spread = max(0.0, s2d - (w0 + w3) / kp)
    mde = {k: Z * math.sqrt((spread + (w0 + w3) / k) / N_MAIN) for k in K_CHOICES}
    chosen = next((k for k in K_CHOICES if mde[k] <= MDE_TARGET), K_CHOICES[-1])
    return {"pilot_problems": len(keys), "pilot_samples": kp, "within_A0": w0, "within_A3": w3,
            "diff_variance": s2d, "effect_spread_variance": spread, "effect_spread_points": 100 * math.sqrt(spread),
            "pilot_diff_points": 100 * statistics.fmean(y - x for x, y in zip(r0, r3)),
            "mde_points": {str(k): round(100 * v, 3) for k, v in mde.items()}, "K": chosen}


def state_rule(name_errors: int, code_runs: int) -> dict:
    share = name_errors / code_runs if code_runs else 0.0
    return {"name_errors": name_errors, "code_runs": code_runs, "name_error_share": share,
            "state": "cumulative" if share > NAME_ERROR_LIMIT else "newest"}


def load(path: Path) -> dict[str, list[bool]]:
    with path.open(encoding="utf-8") as fh:
        return {r["problem_id"]: [bool(x) for x in r["sample_correct"]] for r in map(json.loads, fh)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("pilot_a0", type=Path)
    p.add_argument("pilot_a3", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    summary = json.loads(Path(str(args.pilot_a3) + ".summary.json").read_text(encoding="utf-8"))
    rules = {"k_rule": k_rule(load(args.pilot_a0), load(args.pilot_a3)),
             "state_rule": state_rule(int(summary["name_errors"]), int(summary["code_runs"]))}
    text = json.dumps(rules, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
