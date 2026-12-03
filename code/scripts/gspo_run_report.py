"""Per-step report of a GSPO run from its per-answer statistics (metrics reference, "GSPO — Every-Step Metrics",
"RL Mismatch Metrics"; spec sections 3.7, 3.10, 3.11, 3.13; evidence portfolio item 22).

Our Megatron patch writes one JSON row per answer and optimizer update to RUN_DIR/seq_stats/rank*.jsonl (iteration,
log_ratio, advantage, clipped, kl, tokens, and gap/d3/w2 when the engine's log-probs are present). One GSPO step is
4 updates on the same rollouts, so k = iteration % 4 is the staleness of the mini-batch: k = 0 has ratio exactly 1.

Per step this prints one JSON line:
  KL: mean, median and p99 over answers (the reference reports both, not only the mean);
  clipping: the share clipped in the direction of the advantage, overall on mini-batches 2-4 (k >= 1) and by k;
  ratio drift: max |s - 1| by k (MAI's Figure 3);
  mismatch: token-weighted means of gap (|log p_train - log p_gen|), d3 and w2, and d3's peak/median over answers;
and the alarms of the reference: the 10-step mean KL above 0.1, clipping above 0.30 on mini-batches 2-4, and k = 0
not exactly 1 (a numerical-alignment fault).

Usage: python -I gspo_run_report.py RUN_DIR [--updates-per-step 4] [--out RUN_DIR/gspo_report.jsonl]
"""

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

KL_LIMIT, KL_WINDOW, CLIP_LIMIT = 0.1, 10, 0.30


def quantile(values: list[float], q: float) -> float | None:
    """The q-quantile by linear interpolation (None for no values)."""
    if not values:
        return None
    v = sorted(values)
    pos = q * (len(v) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def load_rows(run_dir: Path) -> list[dict]:
    rows = []
    for path in sorted((run_dir / "seq_stats").glob("rank*.jsonl")):
        rows += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if r.get("iteration") is not None]


def step_report(rows: list[dict], updates_per_step: int) -> dict:
    """The statistics of one GSPO step from its answers' rows (all updates of the step)."""
    kls = [r["kl"] for r in rows]
    by_k = defaultdict(list)
    for r in rows:
        by_k[r["iteration"] % updates_per_step].append(r)
    later = [r for k, rs in by_k.items() if k >= 1 for r in rs]
    out = {
        "answers": len(rows), "updates": len(by_k),
        "kl_mean": statistics.fmean(kls), "kl_median": quantile(kls, 0.5), "kl_p99": quantile(kls, 0.99),
        "clip_share_k_ge_1": (sum(bool(r["clipped"]) for r in later) / len(later)) if later else None,
        "clip_share_by_k": {k: sum(bool(r["clipped"]) for r in rs) / len(rs) for k, rs in sorted(by_k.items())},
        "max_abs_ratio_minus_1_by_k": {k: max(abs(pow(2.718281828459045, r["log_ratio"]) - 1) for r in rs)
                                       for k, rs in sorted(by_k.items())},
    }
    with_gap = [r for r in rows if "gap" in r]
    if with_gap:
        tokens = sum(r["tokens"] for r in with_gap)
        for key in ("gap", "d3", "w2"):
            out[f"{key}_mean"] = sum(r[key] * r["tokens"] for r in with_gap) / tokens
        d3 = [r["d3"] for r in with_gap]
        median = quantile(d3, 0.5)
        out["d3_peak_over_median"] = (max(d3) / median) if median else None
    return out


def report(rows: list[dict], updates_per_step: int = 4) -> list[dict]:
    """One record per GSPO step (step = iteration // updates_per_step), with the run's alarms."""
    steps = defaultdict(list)
    for r in rows:
        steps[r["iteration"] // updates_per_step].append(r)
    out, kl_history = [], []
    for step in sorted(steps):
        rec = {"step": step, **step_report(steps[step], updates_per_step)}
        kl_history.append(rec["kl_mean"])
        window = kl_history[-KL_WINDOW:]
        rec["kl_mean_last_10_steps"] = statistics.fmean(window)
        alarms = []
        if len(window) == KL_WINDOW and rec["kl_mean_last_10_steps"] > KL_LIMIT:
            alarms.append(f"10-step mean KL {rec['kl_mean_last_10_steps']:.3f} > {KL_LIMIT}: beta 0.01 -> 0.05, "
                          "then halve the rate (decision 20)")
        if rec["clip_share_k_ge_1"] is not None and rec["clip_share_k_ge_1"] > CLIP_LIMIT:
            alarms.append(f"clipping {rec['clip_share_k_ge_1']:.2f} > {CLIP_LIMIT} on mini-batches 2-4: the policy "
                          "moves too fast")
        if rec["max_abs_ratio_minus_1_by_k"].get(0, 0.0) != 0.0:
            alarms.append("the first mini-batch's ratio is not exactly 1: numerical alignment (check the kernels)")
        rec["alarms"] = alarms
        out.append(rec)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--updates-per-step", type=int, default=4)
    ap.add_argument("--out", type=Path, help="write the records here too (default: RUN_DIR/gspo_report.jsonl)")
    args = ap.parse_args(argv)
    rows = load_rows(args.run_dir)
    if not rows:
        print(f"no seq_stats rows under {args.run_dir}", file=sys.stderr)
        return 1
    records = report(rows, args.updates_per_step)
    out = args.out or args.run_dir / "gspo_report.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    print(f"{'step':>5} {'answers':>7} {'KL mean':>8} {'median':>8} {'p99':>8} {'clip k>=1':>9} {'gap':>8} "
          f"{'d3':>8} {'w2':>7}  alarms")
    for r in records:
        f = lambda key, spec: format(r[key], spec) if r.get(key) is not None else "-"  # noqa: E731
        print(f"{r['step']:>5} {r['answers']:>7} {f('kl_mean', '8.4f')} {f('kl_median', '8.4f')} {f('kl_p99', '8.4f')}"
              f" {f('clip_share_k_ge_1', '9.3f')} {f('gap_mean', '8.4f')} {f('d3_mean', '8.5f')} {f('w2_mean', '7.4f')}"
              f"  {'; '.join(r['alarms'])}")
    print(f"wrote {len(records)} steps to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
