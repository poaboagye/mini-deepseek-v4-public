"""Run 3: does GSPO improve held-out accuracy on MiniMind? (LR 1e-6, 300 steps)

The test, its definitions and the predictions were written before the run, in the lab notebook entry
"2026-11-23 15:37 · Plan for Run 3"; they are repeated here and must not be changed after the run.

  Seed check   The two step-0 evaluations (same weights, same evaluation seed) give identical per-problem results.
  Learning     Per-problem accuracy at step 300 minus at step 0, averaged over the 200 held-out problems. Claim
               learning only if the 95% bootstrap percentile interval (10,000 resamples over problems, seed 0) lies
               above 0. A t-interval is reported alongside.
  Instability  The first step where the 10-step rolling mean of the KL before each step's first update exceeds 0.5,
               or the 10-step rolling mean of the median response length drops below 20 tokens. Results after it
               do not count: the learning test then uses the last evaluation before that step.
  Predictions  (1) the learning test passes; (2) the training solve rate over steps 281-300 is above 0.048;
               (3) the 10-step rolling first-mini-batch KL at the end is between 0.3 and 0.5; (4) the truncated
               share over steps 281-300 is below 0.034; (5) no instability rule fires.

Usage (from MyModel/code):  python3 scripts/analyze_run3.py [tag]      (default tag: run3_1e-6)
"""
from __future__ import annotations

import statistics as st
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "scripts"))
from analyze_run2b import gpu_stats, load, mean  # noqa: E402
from rl.stats import paired_ci, rolling_mean  # noqa: E402

KL_LIMIT, LEN_LIMIT, WINDOW = 0.5, 20.0, 10
WEIGHTS = CODE / "third_party" / "minimind" / "out" / "gspo_run3_768.pth"


def verdict(ok: bool) -> str:
    return "HELD" if ok else "DID NOT HOLD"


def fmt(x: float | None, spec: str = ".3f") -> str:
    return "n/a" if x is None else format(x, spec)


def main(tag: str) -> None:
    run = load(tag)
    steps, evals, header = run["steps"], run["eval"], run["header"][0]
    print(f"Run {tag}: commit {header['git_commit']} dirty={header['git_dirty']} | {len(steps)} steps | "
          f"{len(evals)} evaluations")

    step0 = [e for e in evals if e["eval_step"] == 0]
    seed_ok = len(step0) == 2 and step0[0]["eval_correct_per_problem"] == step0[1]["eval_correct_per_problem"]
    print(f"\nSeed check (the two step-0 evaluations are identical): "
          f"{'PASSED' if seed_ok else 'FAILED, so the learning test is invalid'}")

    kl_roll = rolling_mean([r["first_minibatch_kl"] for r in steps], WINDOW)
    len_roll = rolling_mean([r["response_len_median"] for r in steps], WINDOW)
    unstable = next((r["step"] for r, k, n in zip(steps, kl_roll, len_roll)
                     if (k is not None and k > KL_LIMIT) or (n is not None and n < LEN_LIMIT)), None)
    print("Instability rule: " + ("did not fire" if unstable is None else f"FIRED at step {unstable}"))

    by_step: dict[int, dict] = {}
    for e in evals:
        by_step.setdefault(e["eval_step"], e)  # first record per step; step 0 has two (the seed check)
    samples, base = by_step[0]["eval_samples"], by_step[0]["eval_correct_per_problem"]
    usable = [s for s in sorted(by_step) if unstable is None or s < unstable]
    print(f"\nHeld-out accuracy ({len(base)} problems x {samples} samples, eval set {by_step[0]['eval_set_sha256']}; "
          f"intervals here use 2,000 resamples):")
    for s in sorted(by_step):
        cur = by_step[s]["eval_correct_per_problem"]
        ci = paired_ci([(c - b) / samples for c, b in zip(cur, base)], resamples=2000)
        note = "" if s in usable else "  (after instability: not used)"
        print(f"  step {s:>3}: accuracy {by_step[s]['eval_accuracy']:.4f} | change vs step 0 {ci['mean']:+.4f} "
              f"[bootstrap {ci['boot_lo']:+.4f}, {ci['boot_hi']:+.4f}; t {ci['t_lo']:+.4f}, {ci['t_hi']:+.4f}]{note}")

    final = max(usable)
    final_counts = by_step[final]["eval_correct_per_problem"]
    ci = paired_ci([(c - b) / samples for c, b in zip(final_counts, base)], resamples=10_000, seed=0)
    learned = seed_ok and ci["boot_lo"] > 0
    changed = sum(c != b for c, b in zip(final_counts, base))
    print(f"\nLearning test (step {final} vs step 0, 10,000 resamples): mean change {ci['mean']:+.4f}, 95% bootstrap "
          f"[{ci['boot_lo']:+.4f}, {ci['boot_hi']:+.4f}], t [{ci['t_lo']:+.4f}, {ci['t_hi']:+.4f}] -> "
          f"{'LEARNING CLAIMED' if learned else 'no learning claim'} ({changed} of {len(base)} problems changed)")

    last20 = steps[-20:]
    solve, trunc, kl_end = mean([r["solve_rate"] for r in last20]), mean([r["truncated_fraction"] for r in last20]), kl_roll[-1]
    window = f"steps {last20[0]['step']}-{last20[-1]['step']}"
    print("\nPredictions (written before the run):")
    print(f"  (1) the learning test passes: {verdict(learned)}")
    print(f"  (2) training solve rate, {window}, above 0.048: {solve:.4f} -> {verdict(solve > 0.048)}")
    print(f"  (3) rolling first-mini-batch KL at the end in [0.3, 0.5]: {fmt(kl_end, '.4f')} -> "
          f"{verdict(kl_end is not None and 0.3 <= kl_end <= 0.5)}")
    print(f"  (4) truncated share, {window}, below 0.034: {trunc:.4f} -> {verdict(trunc < 0.034)}")
    print(f"  (5) no instability rule fires: {verdict(unstable is None)}")

    print("\nTraining in 50-step windows: solve rate | groups mixed/all-correct/all-wrong | median length | truncated | "
          "first-mini-batch KL | grad norm median")
    for i in range(0, len(steps), 50):
        w = steps[i:i + 50]
        norms = [mb["grad_norm"] for r in w for mb in r["minibatches"]]
        print(f"  steps {w[0]['step']:>3}-{w[-1]['step']:>3}: {mean([r['solve_rate'] for r in w]):.3f} | "
              f"{sum(r['groups_mixed'] for r in w)}/{sum(r['groups_all_correct'] for r in w)}/"
              f"{sum(r['groups_all_wrong'] for r in w)} | {mean([r['response_len_median'] for r in w]):.0f} | "
              f"{mean([r['truncated_fraction'] for r in w]):.3f} | {mean([r['first_minibatch_kl'] for r in w]):.3f} | "
              f"{st.median(norms) if norms else float('nan'):.1f}")

    print("\nDrift on the fixed probe (updates: K3 | mean |d log p| | probe sequences outside the clip window):")
    for p in run["probe"]:
        print(f"  {p['probe_updates']:>4} updates (step {p['at_step']:>3}): {p['probe_k3_mean']:.3e} | "
              f"{p['probe_abs_dlogp_mean']:.3e} | {p['probe_seq_outside_window']:.0%}")

    alerts: dict[str, int] = {}
    for r in steps:
        for a in r["alerts"]:
            alerts[a] = alerts.get(a, 0) + 1
    print(f"\nAlerts (steps): {alerts or 'none'}")
    print(f"Time: {sum(r['seconds'] for r in steps) / 60:.1f} min of training steps, "
          f"{sum(e['eval_seconds'] for e in evals) / 60:.1f} min of evaluation | peak memory "
          f"{max(r['train_peak_mib'] for r in steps)} MiB training, {max(r['reserved_peak_mib'] for r in steps)} MiB reserved")
    print(f"GPU: {gpu_stats(tag)}")
    if WEIGHTS.exists():
        print(f"Saved weights: {WEIGHTS.name}, {WEIGHTS.stat().st_size / 2**20:.0f} MiB (an fp16 save would be about half)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "run3_1e-6")
