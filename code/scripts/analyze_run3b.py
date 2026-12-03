"""Run 3b: Run 3 repeated with a new seed and every fix. The checks, the test, the definitions and the predictions are
fixed in the lab notebook entry "Plan for Run 3b" before the run, and are repeated here; they must not change after it.

  Config      Run 3's training config exactly (GSPO, reward, LR 1e-6, G = 8, 16 prompts, beta 0.01, 300 steps, warm-up
              tier; evaluation every 50 steps on the same 200 held-out problems x 8 answers, evaluation seed 4321), with
              --seed 1, every answer and the weights saved at each evaluation, and --deterministic as the plan sets it.
  Checks      K1 the two step-0 evaluations give identical answers, text for text, and identical counts;
              K2 the held-out set (hash), evaluation seed, problems and answers per problem equal Run 3's;
              K3 a clean commit, the planned seed and deterministic setting, and 300 steps.
              A failed check makes the learning test invalid.
  Learning    Per-problem accuracy at step 300 minus at step 0, averaged over the 200 problems. 95% bootstrap
              percentile interval (10,000 resamples over problems, seed 0); learning is claimed only if its lower end is
              above 0 and every check passes. A t-interval is reported alongside. There is no exclusion rule (decided
              2026-11-23 18:20): the test always compares step 300 with step 0.
  Format      The step-1 rule (rl/answers.py; scripts/analyze_answers.py) at step 300: format share (dC - dG) / dC on
              the non-ambiguous problems, 95% bootstrap interval (2,000 resamples, seed 0), read against 0.5.
  Predictions (P1) the learning test passes; (P2) the format-share interval at step 300 lies entirely below 0.5;
              (P3) the 10-step mean of the median answer length falls below 20 tokens within the first 50 steps;
              (P4) the training solve rate over steps 281-300 is above 0.048; (P5) the 10-step mean of the
              first-mini-batch KL stays below 0.6 throughout.
  Reported, not tested: accuracy by problem type (added 2026-11-24 after an external review); the held-out trajectory; whether Run 3's step-300 change lies inside Run 3b's interval; the
              mixed-group length gap; the entropy proxy; answers per group; answers with no number or at the cap; KL;
              probe drift; alerts; time; memory.

Usage (from MyModel/code):  python3 scripts/analyze_run3b.py [tag]      (default tag: run3b_1e-6)
"""
from __future__ import annotations

import statistics as st
import sys
from fractions import Fraction
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "scripts"))
from analyze_answers import (answer_sets, classes_of, evals_at, format_share, per_problem, per_template,  # noqa: E402
                             print_per_template, verdict)
from analyze_run2b import gpu_stats, load  # noqa: E402
from rl.answers import is_ambiguous  # noqa: E402
from rl.stats import paired_ci, rolling_mean  # noqa: E402

RUN3 = "run3_1e-6"
EXPECTED_SEED = 1
EXPECTED_DETERMINISTIC = "on"   # set by the plan from the 18:59 diagnostic
WINDOW, LEN_LIMIT, KL_LIMIT, SOLVE_BAR = 10, 20.0, 0.6, 0.048


def held(ok: bool) -> str:
    return "HELD" if ok else "DID NOT HOLD"


def avg(values: list) -> float | None:
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else None


def fmt(x: float | None, spec: str = ".3f") -> str:
    return "n/a" if x is None else format(x, spec)


def main(tag: str) -> int:
    run, run3 = load(tag), load(RUN3)
    header, steps = run["header"][0], run["steps"]
    sets = answer_sets(tag)
    by_step: dict[int, dict] = {}
    for e in run["eval"]:
        by_step.setdefault(e["eval_step"], e)  # first record per step; step 0 has two (the seed check)
    problems, samples = by_step[0]["eval_problems"], by_step[0]["eval_samples"]
    print(f"Run {tag}: commit {header['git_commit']} dirty={header['git_dirty']} | seed {header['args']['seed']} | "
          f"deterministic {header['args'].get('deterministic')} | {len(steps)} steps | {len(run['eval'])} evaluations")

    step0 = evals_at(run, 0)
    k1 = (len(step0) == 2 and step0[0] == step0[1] and len(sets.get(0, [])) == 2
          and [a["response"] for a in sets[0][0]] == [a["response"] for a in sets[0][1]])
    r3 = run3["eval"][0]
    k2 = (by_step[0]["eval_set_sha256"] == r3["eval_set_sha256"] and by_step[0]["eval_seed"] == r3["eval_seed"]
          and problems == r3["eval_problems"] and samples == r3["eval_samples"])
    k3 = (not header["git_dirty"] and header["args"]["seed"] == EXPECTED_SEED
          and header["args"].get("deterministic") == EXPECTED_DETERMINISTIC and len(steps) == 300)
    valid = k1 and k2 and k3
    print("\nChecks (a failure makes the learning test invalid):")
    print(f"  K1 two step-0 evaluations identical, text for text: {'PASS' if k1 else 'FAIL'}")
    print(f"  K2 same held-out set, evaluation seed and answers per problem as Run 3: {'PASS' if k2 else 'FAIL'}")
    print(f"  K3 clean commit, seed {EXPECTED_SEED}, deterministic {EXPECTED_DETERMINISTIC}, 300 steps: "
          f"{'PASS' if k3 else 'FAIL'}")
    print(f"  (reported) step-0 counts equal Run 3's step-0 counts: {step0[0] == evals_at(run3, 0)[0]}")

    base = by_step[0]["eval_correct_per_problem"]
    print(f"\nHeld-out accuracy ({problems} problems x {samples} answers; intervals here use 2,000 resamples):")
    for s in sorted(by_step):
        cur = by_step[s]["eval_correct_per_problem"]
        ci = paired_ci([(c - b) / samples for c, b in zip(cur, base)], resamples=2000)
        print(f"  step {s:>3}: accuracy {by_step[s]['eval_accuracy']:.4f} | change {ci['mean']:+.4f} "
              f"[bootstrap {ci['boot_lo']:+.4f}, {ci['boot_hi']:+.4f}; t {ci['t_lo']:+.4f}, {ci['t_hi']:+.4f}]")

    final = by_step[300]["eval_correct_per_problem"]
    ci = paired_ci([(c - b) / samples for c, b in zip(final, base)], resamples=10_000, seed=0)
    learned = valid and ci["boot_lo"] > 0
    print(f"\nLearning test (step 300 vs step 0, 10,000 resamples): mean change {ci['mean']:+.4f}, 95% bootstrap "
          f"[{ci['boot_lo']:+.4f}, {ci['boot_hi']:+.4f}], t [{ci['t_lo']:+.4f}, {ci['t_hi']:+.4f}] -> "
          f"{'LEARNING CLAIMED' if learned else 'no learning claim'}")
    r3_base = evals_at(run3, 0)[0]
    r3_final = evals_at(run3, 300)[0]
    r3_change = sum(c - b for c, b in zip(r3_final, r3_base)) / samples / problems
    print(f"  (reported) Run 3's step-300 change {r3_change:+.4f} lies "
          f"{'inside' if ci['boot_lo'] <= r3_change <= ci['boot_hi'] else 'outside'} Run 3b's interval")

    ans0, ans300 = sets[0][0], sets[300][0]
    # Added 2026-11-24 (external review), after the run and outside its pre-set test: reported, not tested.
    print_per_template(per_template(ans0, ans300, samples), "step 0", "step 300")
    one_row = {a["problem"]: a for a in ans0}
    ambiguous = {p for p, a in one_row.items() if not a["numeric"] or is_ambiguous(a["question"], Fraction(a["gold"]))}
    keep = [p for p in range(problems) if p not in ambiguous]
    c0, g0 = per_problem(ans0, classes_of(ans0), keep, samples)
    c1, g1 = per_problem(ans300, classes_of(ans300), keep, samples)
    dc, dg = [b - a for a, b in zip(c0, c1)], [b - a for a, b in zip(g0, g1)]
    point, lo, hi, skipped = format_share(dc, dg)
    print(f"\nFormat test at step 300 ({len(keep)} non-ambiguous problems): dC {avg(dc):+.4f}, dG {avg(dg):+.4f}, "
          f"format share {fmt(point, '.2f')} [{fmt(lo, '.2f')}, {fmt(hi, '.2f')}] ({skipped} resamples skipped) -> "
          f"{verdict(lo, hi)}")

    len_roll = rolling_mean([r["response_len_median"] for r in steps], WINDOW)
    first_short = next((r["step"] for r, n in zip(steps, len_roll) if n is not None and n < LEN_LIMIT), None)
    kl_roll = rolling_mean([r["first_minibatch_kl"] for r in steps], WINDOW)
    kl_max, kl_step = max((k, r["step"]) for k, r in zip(kl_roll, steps) if k is not None)
    solve = avg([r["solve_rate"] for r in steps[-20:]])
    print("\nPredictions (written before the run):")
    print(f"  (P1) the learning test passes: {held(learned)}")
    print(f"  (P2) format-share interval at step 300 entirely below 0.5: {fmt(hi, '.2f')} -> "
          f"{held(hi is not None and hi < 0.5)}")
    print(f"  (P3) 10-step median length below {LEN_LIMIT:.0f} tokens within 50 steps: first at step {first_short} -> "
          f"{held(first_short is not None and first_short <= 50)}")
    print(f"  (P4) training solve rate, steps 281-300, above {SOLVE_BAR}: {solve:.4f} -> {held(solve > SOLVE_BAR)}")
    print(f"  (P5) 10-step first-mini-batch KL below {KL_LIMIT} throughout: max {kl_max:.4f} at step {kl_step} -> "
          f"{held(kl_max < KL_LIMIT)}")

    print("\nTraining in 50-step windows: solve | mixed/all-correct/all-wrong groups | median length | truncated | "
          "no number | KL | grad norm | gap wrong-correct | entropy proxy | answers/finals per group")
    for i in range(0, len(steps), 50):
        w = steps[i:i + 50]
        norms = [mb["grad_norm"] for r in w for mb in r["minibatches"]]
        print(f"  {w[0]['step']:>3}-{w[-1]['step']:>3}: {avg([r['solve_rate'] for r in w]):.3f} | "
              f"{sum(r['groups_mixed'] for r in w)}/{sum(r['groups_all_correct'] for r in w)}/"
              f"{sum(r['groups_all_wrong'] for r in w)} | {avg([r['response_len_median'] for r in w]):.0f} | "
              f"{avg([r['truncated_fraction'] for r in w]):.3f} | "
              f"{1 - avg([r['answer_found_fraction'] for r in w]):.3f} | "
              f"{fmt(avg([r['first_minibatch_kl'] for r in w]))} | {fmt(st.median(norms) if norms else None, '.1f')} | "
              f"{fmt(avg([r.get('mixed_len_gap_wrong_minus_correct') for r in w]), '+.1f')} | "
              f"{fmt(avg([r.get('sampled_token_nll') for r in w]))} | "
              f"{fmt(avg([r.get('distinct_answers_per_group') for r in w]), '.2f')}/"
              f"{fmt(avg([r.get('distinct_final_numbers_per_group') for r in w]), '.2f')}")

    print("\nDrift on the fixed probe (updates: K3 | mean |d log p| | outside the window, either edge):")
    for p in run["probe"]:
        print(f"  {p['probe_updates']:>4} updates (step {p['at_step']:>3}): {p['probe_k3_mean']:.3e} | "
              f"{p['probe_abs_dlogp_mean']:.3e} | {p['probe_seq_outside_window']:.0%}")
    alerts: dict[str, int] = {}
    for r in steps:
        for a in r["alerts"]:
            alerts[a] = alerts.get(a, 0) + 1
    print(f"\nAlerts (steps): {alerts or 'none'}")
    print(f"Time: {sum(r['seconds'] for r in steps) / 60:.1f} min of training steps "
          f"({avg([r['seconds'] for r in steps]):.2f} s per step), "
          f"{sum(e['eval_seconds'] for e in run['eval']) / 60:.1f} min of evaluation | peak memory "
          f"{max(r['train_peak_mib'] for r in steps)} MiB training, {max(r['reserved_peak_mib'] for r in steps)} MiB "
          f"reserved")
    print(f"GPU: {gpu_stats(tag)}")
    return 0 if valid else 3


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "run3b_1e-6"))
