"""The pre-registered tests of Part 05 (lab notebook, 2026-12-19 19:29 UTC), from the main run's EVAL_RESULTS files.

- H1, primary: avg@K on MATH-500, A3 against A0: the mean of the per-problem differences, its SE and t, the sign-flip
  permutation p (20,000 flips, seed 0) and a 95% bootstrap interval (10,000 resamples, seed 0). The same numbers as
  analyze_control.py eval, recomputed here so the report is in one place.
- H2: the A3 - A0 difference is larger on code bait than on MATH-500: Welch's t on the two sets' per-problem
  differences, two-sided, and a 95% bootstrap interval for the difference of their means (problems resampled within
  each set).
- H3: reliability moves more than reach, on MATH-500: (pass^K of A3 - pass^K of A0) - (pass@K of A3 - pass@K of A0).
  At k = K the unbiased per-problem estimators are "all K samples right" and "at least one right", so each problem
  contributes e = (all_A3 - all_A0) - (any_A3 - any_A0); the test is the sign-flip p on e, with a 95% bootstrap.
- A1 against A3 on MATH-500, paired as H1.
- H2, H3 and A1 against A3 are Holm-adjusted together. H1 is the single primary test and is not adjusted.

Usage (from code/): python scripts/analyze_part05.py OUT_DIR [--json REPORT]
  OUT_DIR holds math500_A0.jsonl, math500_A3.jsonl, math500_A1.jsonl, codebait300_A0.jsonl and codebait300_A3.jsonl
  (scripts/part05_run.sh). Needs scipy for Welch's p.
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from rl.stats import paired_ci, sign_flip_p, welch_t  # noqa: E402

FLIPS, RESAMPLES, SEED = 20_000, 10_000, 0


def load(path: Path) -> dict[str, list[bool]]:
    with path.open(encoding="utf-8") as fh:
        return {r["problem_id"]: [bool(x) for x in r["sample_correct"]] for r in map(json.loads, fh)}


def paired(before: dict, after: dict) -> dict:
    keys = sorted(set(before) & set(after))
    diffs = [sum(after[k]) / len(after[k]) - sum(before[k]) / len(before[k]) for k in keys]
    ci = paired_ci(diffs, RESAMPLES, SEED)
    se = ci["sd"] / math.sqrt(len(diffs))
    return {"problems": len(keys), "before": sum(sum(before[k]) / len(before[k]) for k in keys) / len(keys),
            "after": sum(sum(after[k]) / len(after[k]) for k in keys) / len(keys), "diff": ci["mean"], "se": se,
            "t": ci["mean"] / se if se else None, "sign_flip_p": sign_flip_p(diffs, FLIPS, SEED),
            "boot_lo": ci["boot_lo"], "boot_hi": ci["boot_hi"]}


def differences(before: dict, after: dict) -> list[float]:
    keys = sorted(set(before) & set(after))
    return [sum(after[k]) / len(after[k]) - sum(before[k]) / len(before[k]) for k in keys]


def two_sample(a: list[float], b: list[float]) -> dict:
    """Welch's t for mean(b) - mean(a), two-sided, with a bootstrap 95% interval (each set resampled on its own)."""
    from scipy.stats import t as t_dist
    w = welch_t(a, b)
    p = 2 * t_dist.sf(abs(w["t"]), w["df"]) if math.isfinite(w["t"]) else 0.0
    rng = random.Random(SEED)
    boots = sorted(sum(b[rng.randrange(len(b))] for _ in b) / len(b) - sum(a[rng.randrange(len(a))] for _ in a) / len(a)
                   for _ in range(RESAMPLES))
    return {**w, "p": p, "boot_lo": boots[int(0.025 * RESAMPLES)], "boot_hi": boots[int(0.975 * RESAMPLES) - 1],
            "n_a": len(a), "n_b": len(b)}


def reliability_minus_reach(before: dict, after: dict) -> dict:
    keys = sorted(set(before) & set(after))
    e, parts = [], {"all_before": 0, "all_after": 0, "any_before": 0, "any_after": 0}
    for k in keys:
        a0, a1 = all(before[k]), all(after[k])
        y0, y1 = any(before[k]), any(after[k])
        e.append((a1 - a0) - (y1 - y0))
        parts["all_before"] += a0
        parts["all_after"] += a1
        parts["any_before"] += y0
        parts["any_after"] += y1
    n = len(keys)
    ci = paired_ci(e, RESAMPLES, SEED)
    return {"problems": n, "pass_hat_K_before": parts["all_before"] / n, "pass_hat_K_after": parts["all_after"] / n,
            "pass_at_K_before": parts["any_before"] / n, "pass_at_K_after": parts["any_after"] / n,
            "diff": ci["mean"], "sign_flip_p": sign_flip_p(e, FLIPS, SEED), "boot_lo": ci["boot_lo"],
            "boot_hi": ci["boot_hi"]}


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm's step-down adjustment."""
    order = sorted(pvalues, key=pvalues.get)
    m, running, out = len(order), 0.0, {}
    for i, name in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvalues[name]))
        out[name] = running
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out_dir", type=Path)
    p.add_argument("--json", type=Path)
    args = p.parse_args(argv)
    d = args.out_dir
    m0, m3, m1 = (load(d / f"math500_{a}.jsonl") for a in ("A0", "A3", "A1"))
    c0, c3 = (load(d / f"codebait300_{a}.jsonl") for a in ("A0", "A3"))
    report = {"H1_math500_A3_vs_A0": paired(m0, m3),
              "H2_codebait_minus_math500": two_sample(differences(m0, m3), differences(c0, c3)),
              "H3_reliability_minus_reach": reliability_minus_reach(m0, m3),
              "A1_vs_A3_math500": paired(m1, m3),
              "codebait_A3_vs_A0": paired(c0, c3)}
    report["holm"] = holm({"H2": report["H2_codebait_minus_math500"]["p"],
                           "H3": report["H3_reliability_minus_reach"]["sign_flip_p"],
                           "A1_vs_A3": report["A1_vs_A3_math500"]["sign_flip_p"]})
    text = json.dumps(report, indent=2)
    print(text)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
