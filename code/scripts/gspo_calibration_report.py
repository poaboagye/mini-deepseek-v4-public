"""The GSPO learning-rate calibration (spec section 3.13, decision 6), decided by its pre-registered rule.

Input: the run directories of the three calibration runs (CALIBRATION=1 GSPO_LR=<rate> gspo.sh), each with
seq_stats/rank*.jsonl, the per-answer training statistics written by our Megatron patch.

  C(rate) = the share of mini-batch 2-4 answers clipped in the direction of their advantage. The mini-batches are the
            4 optimizer updates of the run's one GSPO step, identified by their order; the first has ratio exactly 1,
            so it is left out.
  Rule:     the HIGHEST rate with C <= 0.30. If none passes, 1e-7. (If a run is missing, the rule is applied to the
            rates present; with none, the fallback is 3e-7.)

Usage: python -I gspo_calibration_report.py --run 1e-7=<run_dir> --run 3e-7=<run_dir> --run 1e-6=<run_dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

THRESHOLD = 0.30
NONE_PASS = 1e-7
NO_RUNS = 3e-7


def clipped_share(run_dir: Path) -> tuple[float, int]:
    """(C, number of answers counted) from a calibration run's per-answer statistics."""
    rows = []
    for path in sorted((run_dir / "seq_stats").glob("rank*.jsonl")):
        rows += [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
    iterations = sorted({r["iteration"] for r in rows})
    if len(iterations) != 4:
        raise ValueError(f"{run_dir}: expected the 4 updates of one GSPO step, found iterations {iterations}")
    later = [r for r in rows if r["iteration"] in iterations[1:]]
    return sum(bool(r["clipped"]) for r in later) / len(later), len(later)


def choose(shares: dict[float, float]) -> float:
    passing = [rate for rate, c in shares.items() if c <= THRESHOLD]
    if passing:
        return max(passing)
    return NONE_PASS if shares else NO_RUNS


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", action="append", default=[], help="RATE=RUN_DIR, once per calibration run")
    args = ap.parse_args()
    shares = {}
    for item in args.run:
        rate, run_dir = item.split("=", 1)
        c, n = clipped_share(Path(run_dir))
        shares[float(rate)] = c
        print(f"rate {float(rate):.0e}: C = {c:.3f} over {n} answers (mini-batches 2-4) -> "
              f"{'passes' if c <= THRESHOLD else 'fails'} (C <= {THRESHOLD})")
    chosen = choose(shares)
    print(f"chosen GSPO_LR = {chosen:.0e}")
    print(json.dumps({"shares": {f"{k:.0e}": v for k, v in shares.items()}, "chosen": chosen}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
