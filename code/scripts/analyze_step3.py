"""Step 3, the on-policy dense GSPO baseline: checks, tests, claims and predictions as in the lab notebook's "Plan:
step 3" (approved 2026-11-24), written before any step-3 run, with the amendments recorded there after the
independent review of this script (K4's attribution and the stop rule's implementation).

Arms (logs/minimind_gspo_step3_<arm>_s<seed>.jsonl and _eval_answers.jsonl, written by scripts/step3.sh):
  A  1e-7, seeds 0 1 2, all four warm-up types           headline
  B  3e-7, seed 0, all four types                         exploratory: reported, never a claim
  W  1e-7, seeds 0 1 2, "What is N times N?" withheld    transfer; runs only if arm A passes in at least 2 of 3 seeds
Temperature-1 evaluations of saved weights: logs/minimind_gspo_step3_t1_<name>.jsonl (name step0, or <arm>_s<seed>).

Checks (a failure makes the test invalid):
  K1 the run's two step-0 evaluations are identical, answer for answer
  K2 its held-out set (hash), evaluation seed, problems and answers per problem equal Run 3b's, and its evaluation
     sampling is 0.8 / 50 / 0.85
  K3 clean commit, the same commit as the arm's first run, the planned rate, seed and withheld type, deterministic
     on, our engine with untransformed training sampling, 300 steps
  K4 the step-0 evaluations of all runs are identical, answer for answer. A failure cannot be attributed to one run,
     so it makes every run's test invalid until investigated. Reported alongside: whether they equal Run 3b's
     step-0 answers (same weights and evaluation seed; our engine reproduced MiniMind's tokens on one batch, G1).
Per run: mean per-problem accuracy change, step 300 minus step 0, over the 200 problems, 95% bootstrap percentile
  interval (10,000 resamples over problems, seed 0), and a t-interval reported; the run passes if the lower end is
  above 0 and every check passes. No exclusion rule: step 300 is always compared with step 0. A run that did not
  finish is reported as incomplete and does not pass.
Stop rule: a run that fails (for example out of memory), has a crash alert (non-finite loss or a gradient-norm spike
  above 10x), or has 10 or more steps with the sampler-learner mismatch alert stops its arm: the arm's remaining
  seeds are not run (scripts/step3.sh asks --stop_check after each run) and the arm makes no claim.
Claims: arm A "raised held-out final-answer accuracy" only if all 3 seeds pass and the arm did not stop; 2 of 3 is
  reported as partial replication, without a claim. Transfer (arm W): a x b's per-type change passes (interval's
  lower end above 0) in all 3 W seeds, each run valid, and the arm did not stop.
Caveats printed with the report (CAVEATS below).

Usage (from MyModel/code; python3 is enough):
  python3 scripts/analyze_step3.py [--out FILE]          report; JSON to FILE (default logs/step3_analysis.json)
  python3 scripts/analyze_step3.py --w_condition         exit 0 if arm W may run, 3 if not (any other code: error)
  python3 scripts/analyze_step3.py --stop_check ARM SEED exit 0 to go on with the arm, 3 to stop it (other: error)
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "scripts"))

from rl.stats import paired_ci  # noqa: E402

MUL, TWO_OP = "What is N times N?", "What is N + N - N?"
ARMS = {"A": ("1e-7", (0, 1, 2), ""), "B": ("3e-7", (0,), ""), "W": ("1e-7", (0, 1, 2), MUL)}
EVAL_SAMPLING = {"temperature": 0.8, "top_k": 50, "top_p": 0.85}
UNTRANSFORMED = {"temperature": 1.0, "top_k": 0, "top_p": 1.0}
RUN3B = "run3b_1e-6"
STEPS = 300
MISMATCH_STOP = 10
EXIT_NO = 3          # --w_condition: the condition is not met; --stop_check: stop the arm
CAVEATS = (
    "the seeds share one held-out set and its evaluation random numbers: '3 of 3' shows robustness to training "
    "randomness only",
    "per-type intervals are not corrected for multiple comparisons; only arm W's a x b is a pre-specified test",
    "a x b is near the floor at step 0 (a few answers decide its interval): read the counts next to the interval",
    "a x b was chosen as the withheld type partly from Run 3b's per-type results on this same held-out set",
    "the A minus W difference on a x b is not paired (withholding changes every training draw, and each remaining "
    "type is trained about 4/3 as often) and exists only when arm A passed, which biases it upwards",
    "arm B is exploratory: one run at a rate the sweep's rule rejected by 2%",
)


def tag(arm: str, seed: int) -> str:
    return f"step3_{arm}_s{seed}"


def by_step(run: dict) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for e in run["eval"]:
        out.setdefault(e["eval_step"], e)       # the first record per step; step 0 has two (the seed check)
    return out


def checks(run: dict, sets: dict, arm: str, seed: int, ref0: dict, arm_commit: str | None) -> dict[str, bool]:
    """K1-K3 for one run. ref0 is Run 3b's first step-0 evaluation record; arm_commit the commit of the arm's first
    run (None for that first run itself)."""
    lr, _, withheld = ARMS[arm]
    header, steps = run["header"][0], run["steps"]
    args = header.get("args", {})
    step0 = [e["eval_correct_per_problem"] for e in run["eval"] if e["eval_step"] == 0]
    texts0 = [[a["response"] for a in s] for s in sets.get(0, [])]
    k1 = len(step0) == 2 and step0[0] == step0[1] and len(texts0) == 2 and texts0[0] == texts0[1]
    e0 = by_step(run).get(0, {})
    k2 = (e0.get("eval_set_sha256") == ref0["eval_set_sha256"] and e0.get("eval_seed") == ref0["eval_seed"]
          and e0.get("eval_problems") == ref0["eval_problems"] and e0.get("eval_samples") == ref0["eval_samples"]
          and header.get("eval_sampling") == EVAL_SAMPLING)
    k3 = (header.get("git_dirty") is False and (arm_commit is None or header.get("git_commit") == arm_commit)
          and args.get("learning_rate") == float(lr) and args.get("seed") == seed
          and args.get("withhold_template", "") == withheld and args.get("deterministic") == "on"
          and header.get("engine") == "ours" and header.get("train_sampling") == UNTRANSFORMED
          and len(steps) == STEPS and args.get("steps") == STEPS)
    return {"K1": k1, "K2": k2, "K3": k3}


def learning_test(run: dict, valid: bool) -> dict:
    """Run 3b's learning test. A run without a step-300 evaluation (stopped early) does not pass."""
    evals = by_step(run)
    samples = evals[0]["eval_samples"]
    base = evals[0]["eval_correct_per_problem"]
    trajectory = {s: e["eval_accuracy"] for s, e in sorted(evals.items())}
    if STEPS not in evals:
        return {"mean": None, "boot_lo": None, "boot_hi": None, "t_lo": None, "t_hi": None, "valid": False,
                "passes": False, "correct_before": sum(base), "correct_after": None, "answers": len(base) * samples,
                "trajectory": trajectory}
    final = evals[STEPS]["eval_correct_per_problem"]
    ci = paired_ci([(c - b) / samples for c, b in zip(final, base)], resamples=10_000, seed=0)
    return {**{k: ci[k] for k in ("mean", "boot_lo", "boot_hi", "t_lo", "t_hi")}, "valid": valid,
            "passes": valid and ci["boot_lo"] > 0,
            "correct_before": sum(base), "correct_after": sum(final), "answers": len(base) * samples,
            "trajectory": trajectory}


def stop_reason(health: dict | None, failed: str | None = None) -> str | None:
    """Why a run stops its arm (the plan's stop rule), or None."""
    if failed:
        return failed
    if health is None:
        return None
    if health["A"] > 0:
        return f"crash alert in {health['A']} step(s)"
    if health["mismatch_alert_steps"] >= MISMATCH_STOP:
        return f"sampler-learner mismatch alert in {health['mismatch_alert_steps']} steps"
    return None


def type_row(rows: list[dict], shape: str) -> dict | None:
    return next((r for r in rows if r["type"] == shape), None)


def claims(results: dict, stopped: dict[str, str]) -> dict:
    """results: {(arm, seed): {"test": learning_test, "types": per_template rows}}; stopped: {arm: reason}."""
    def seeds(arm):
        return [s for s in ARMS[arm][1] if (arm, s) in results]
    a = [results[("A", s)]["test"] for s in seeds("A")]
    a_pass = sum(t["passes"] for t in a)
    means = [t["mean"] for t in a if t["mean"] is not None]
    a_ok = "A" not in stopped
    out = {"A_seeds": len(a), "A_passes": a_pass, "A_stopped": stopped.get("A"),
           "A_claim": a_ok and len(a) == 3 and a_pass == 3, "A_partial": a_ok and a_pass == 2,
           "A_mean_change": sum(means) / len(means) if len(means) == 3 else None,
           "A_range": (min(means), max(means)) if means else None,
           "W_may_run": a_ok and len(a) == 3 and a_pass >= 2}
    w = [results[("W", s)] for s in seeds("W")]
    if w:
        mul = [(r["test"]["valid"], type_row(r["types"], MUL)) for r in w]
        out["W_stopped"] = stopped.get("W")
        out["W_mul_passes"] = sum(valid and m is not None and m["boot_lo"] > 0 for valid, m in mul)
        out["transfer_claim"] = "W" not in stopped and len(w) == 3 and out["W_mul_passes"] == 3
        w_mul = [m["change"] for valid, m in mul if valid and m is not None]
        a_mul = [r["change"] for s in seeds("A") if results[("A", s)]["test"]["valid"]
                 for r in [type_row(results[("A", s)]["types"], MUL)] if r is not None]
        out["A_minus_W_mul_change"] = (sum(a_mul) / len(a_mul) - sum(w_mul) / len(w_mul)
                                       if a_mul and w_mul else None)
    return out


def predictions(results: dict, health: dict, claim: dict, checks_by_run: dict, k4: bool) -> dict:
    """P1-P8; a prediction without the runs it is about is n/a (None), never "did not hold" or vacuously "held"."""
    a_seeds = [s for s in ARMS["A"][1] if ("A", s) in results]
    if not a_seeds:
        return {k: None for k in ("P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8")}
    full_a = len(a_seeds) == 3
    two_op = [type_row(results[("A", s)]["types"], TWO_OP) for s in a_seeds]
    b = results.get(("B", 0))
    w_seeds = [s for s in ARMS["W"][1] if ("W", s) in results]
    w_mul = [type_row(results[("W", s)]["types"], MUL) for s in w_seeds]
    b_k = health.get(("B", 0), {}).get("K")
    return {
        "P1": claim["A_claim"] if full_a else None,
        "P2": None if claim["A_mean_change"] is None else claim["A_mean_change"] > 0,
        "P3": (all(r["boot_lo"] <= 0 <= r["boot_hi"] for r in two_op)
               if full_a and all(r is not None for r in two_op) else None),
        "P4": None if b_k is None else b_k > 0.1,
        "P5": None if b is None else b["test"]["passes"],
        "P6": all(h["mismatch_alert_steps"] == 0 for h in health.values()),
        "P7": k4 and all(c["K1"] for c in checks_by_run.values()),
        "P8": (sum(r["boot_lo"] <= 0 <= r["boot_hi"] for r in w_mul) >= 2
               if len(w_seeds) == 3 and all(r is not None for r in w_mul) else None),
    }


def t1_checks(run: dict, name: str, ref0: dict) -> dict[str, bool]:
    """A temperature-1 evaluation: two identical passes, the planned sampling, weights, clean commit and held-out set."""
    header, step0 = run["header"][0], [e for e in run["eval"] if e["eval_step"] == 0]
    weights = "full_sft" if name == "step0" else f"gspo_step3_{name}_s300"
    return {"two_identical_passes": len(step0) == 2
            and step0[0]["eval_correct_per_problem"] == step0[1]["eval_correct_per_problem"],
            "sampling": header.get("eval_sampling") == UNTRANSFORMED,
            "weights": header.get("args", {}).get("from_weight") == weights,
            "clean": header.get("git_dirty") is False,
            "held_out": bool(step0) and step0[0].get("eval_set_sha256") == ref0["eval_set_sha256"]}


def stop_markers(logs: Path) -> dict[str, str]:
    """Arms stopped by a failed run, as recorded by scripts/step3.sh (logs/step3_stopped_<arm>.txt)."""
    return {p.stem.rsplit("_", 1)[1]: p.read_text().strip() for p in logs.glob("step3_stopped_*.txt")}


def load_everything(logs: Path | None = None) -> dict:
    from analyze_answers import answer_sets, per_template
    from analyze_onpolicy_sweep import measures
    from analyze_run2b import LOGS, load
    logs = logs or LOGS
    ref = load(RUN3B, logs)
    ref0 = by_step(ref)[0]
    ref_sets = answer_sets(RUN3B, logs)
    ref_texts0 = [a["response"] for a in ref_sets[0][0]]
    ref_types = per_template(ref_sets[0][0], ref_sets[STEPS][0], ref0["eval_samples"])
    results, health, checks_by_run, texts0, incomplete, commits = {}, {}, {}, {}, {}, {}
    for arm, (_, seeds, _) in ARMS.items():
        for seed in seeds:
            t = tag(arm, seed)
            if not (logs / f"minimind_gspo_{t}.jsonl").exists():
                continue
            run = load(t, logs)
            if run["steps"]:
                rows = [{"run_header": True, **run["header"][0]}] + run["steps"] + run["probe"]
                health[(arm, seed)] = {**measures(rows), "complete": len(run["steps"]) == STEPS,
                                       "alert_tally": dict(Counter(a for r in run["steps"] for a in r["alerts"]))}
            try:
                sets = answer_sets(t, logs)
                evals = by_step(run)
                if 0 not in evals or 0 not in sets:
                    raise KeyError("no step-0 evaluation")
            except (IndexError, KeyError, FileNotFoundError) as err:
                incomplete[(arm, seed)] = f"no usable evaluation ({err.__class__.__name__}: {err})"
                continue
            arm_commit = commits.setdefault(arm, run["header"][0].get("git_commit"))   # the arm's first run's commit
            c = checks(run, sets, arm, seed, ref0, arm_commit)
            checks_by_run[(arm, seed)] = c
            samples = evals[0]["eval_samples"]
            results[(arm, seed)] = {"test": learning_test(run, all(c.values())),
                                    "types": per_template(sets[0][0], sets[STEPS][0], samples) if STEPS in sets else []}
            texts0[(arm, seed)] = [a["response"] for a in sets[0][0]]
    first_texts = next(iter(texts0.values()), None)
    k4 = bool(texts0) and all(v == first_texts for v in texts0.values())
    k4_equals_run3b = bool(texts0) and first_texts == ref_texts0
    if texts0 and not k4:          # K4 failed: no run's test is valid until investigated
        for key in results:
            results[key]["test"]["valid"] = results[key]["test"]["passes"] = False
    stopped = dict(stop_markers(logs))
    for (arm, seed), h in sorted(health.items()):
        reason = stop_reason(h)
        if reason and arm not in stopped:
            stopped[arm] = f"{tag(arm, seed)}: {reason}"
    t1, t1_check = {}, {}
    for name in ["step0"] + [f"{a}_s{s}" for a, s in results]:
        if (logs / f"minimind_gspo_step3_t1_{name}.jsonl").exists():
            run = load(f"step3_t1_{name}", logs)
            if run["eval"]:
                t1[name] = by_step(run)[0]
                t1_check[name] = t1_checks(run, name, ref0)
    return {"results": results, "health": health, "checks": checks_by_run, "k4": k4, "k4_equals_run3b": k4_equals_run3b,
            "incomplete": incomplete, "stopped": stopped, "t1": t1, "t1_checks": t1_check, "ref_types": ref_types,
            "commits": commits}


def fmt(x, spec=".4f"):
    return "n/a" if x is None else format(x, spec)


def print_types(rows: list[dict], indent: str = "  ") -> None:
    for row in rows:
        print(f"{indent}{row['type']:<22} {row['problems']:>3} problems ({row['distinct_questions']} distinct) | "
              f"{row['correct_before']:>3} -> {row['correct_after']:>3} of {row['answers']} | {row['change']:+.4f} "
              f"[{row['boot_lo']:+.4f}, {row['boot_hi']:+.4f}]; t [{row['t_lo']:+.4f}, {row['t_hi']:+.4f}]")


def report(d: dict, out: Path) -> dict:
    results, health, checks_by_run = d["results"], d["health"], d["checks"]
    claim = claims(results, d["stopped"])
    print("Step 3: on-policy dense GSPO baseline (checks, tests, claims and predictions fixed before the runs)")
    k4_text = "n/a (no runs)" if not results else "PASS" if d["k4"] else "FAIL: every test invalid until investigated"
    print(f"K4 step-0 evaluations identical across runs: {k4_text}; equal to Run 3b's step-0 answers (reported): "
          f"{d['k4_equals_run3b'] if results else 'n/a'}")
    print(f"commits: {d['commits']}")
    for key, why in sorted(d["incomplete"].items()):
        print(f"\n{key[0]} seed {key[1]}: INCOMPLETE ({why})")
    for (arm, seed), r in sorted(results.items()):
        t, c, h = r["test"], checks_by_run[(arm, seed)], health.get((arm, seed), {})
        label = " [exploratory, no claim]" if arm == "B" else ""
        verdict = ("passes" if t["passes"] else "does not pass") if arm == "B" else \
            ("PASSES" if t["passes"] else "does not pass")
        print(f"\n{arm} seed {seed}{label} ({ARMS[arm][0]}{', withheld ' + ARMS[arm][2] if ARMS[arm][2] else ''}): "
              f"checks {' '.join(k + ('' if v else ' FAIL') for k, v in c.items())} | {t['correct_before']} -> "
              f"{fmt(t['correct_after'], 'd')} of {t['answers']} | change {fmt(t['mean'], '+.4f')} "
              f"[{fmt(t['boot_lo'], '+.4f')}, {fmt(t['boot_hi'], '+.4f')}]; t [{fmt(t['t_lo'], '+.4f')}, "
              f"{fmt(t['t_hi'], '+.4f')}] -> {verdict}")
        print("  trajectory: " + ", ".join(f"{s}: {a:.4f}" for s, a in t["trajectory"].items()))
        print_types(r["types"])
        if h:
            print(f"  health: K {fmt(h['K'])} | C {fmt(h['C'], '.3f')} | L {fmt(h['L'], '.1f')} | alerts "
                  f"{h['alert_tally'] or 'none'} | sampler-learner |d| max {fmt(h['sampler_learner_abs_mean_max'], '.2e')}"
                  f" | suspended {h['suspended_seconds']:.1f} s | {fmt(h['minutes'], '.1f')} min training | reserved "
                  f"peak {h['reserved_peak_mib']} MiB")
    print("\nRun 3b's per-type results, for reference (off-policy sampler, 1e-6, seed 1: descriptive only):")
    print_types(d["ref_types"])
    if d["t1"]:
        print("\nTemperature-1 accuracy (no top-k, no top-p; answers still capped at 256 tokens), 200 problems x 8:")
        base = d["t1"].get("step0")
        for name, e in d["t1"].items():
            bad = [k for k, v in d["t1_checks"][name].items() if not v]
            line = f"  {name:<8} {e['eval_accuracy']:.4f}" + (f"  CHECK FAILED: {bad}" if bad else "")
            if base is not None and name != "step0":
                ci = paired_ci([(c - b) / e["eval_samples"] for c, b in zip(e["eval_correct_per_problem"],
                                                                           base["eval_correct_per_problem"])])
                line += f" | change {ci['mean']:+.4f} [{ci['boot_lo']:+.4f}, {ci['boot_hi']:+.4f}]"
            print(line)
    if d["stopped"]:
        print(f"\nStopped arms: {d['stopped']}")
    verdict = ("RAISED held-out final-answer accuracy (3 of 3 seeds)" if claim["A_claim"] else
               "partial replication (2 of 3), no claim" if claim["A_partial"] else
               f"none{' (arm stopped)' if claim['A_stopped'] else ''}")
    print(f"\nArm A: {claim['A_passes']} of {claim['A_seeds']} seeds pass; mean change "
          f"{fmt(claim['A_mean_change'], '+.4f')}, range {claim['A_range']}; claim: {verdict}")
    print(f"Arm W may run: {claim['W_may_run']}")
    if "transfer_claim" in claim:
        print(f"Transfer: a x b passes in {claim['W_mul_passes']} of 3 valid W seeds; claim: {claim['transfer_claim']};"
              f" A minus W change on a x b: {fmt(claim['A_minus_W_mul_change'], '+.4f')} (descriptive, see caveats)")
    print("\nCaveats:")
    for c in CAVEATS:
        print(f"  - {c}")
    preds = predictions(results, health, claim, checks_by_run, d["k4"])
    print("\nPredictions (written before the runs):")
    for k, v in preds.items():
        print(f"  {k}: {'n/a' if v is None else 'HELD' if v else 'DID NOT HOLD'}")
    data = {"k4": d["k4"], "k4_equals_run3b": d["k4_equals_run3b"], "commits": d["commits"], "claims": claim,
            "predictions": preds, "stopped": d["stopped"],
            "incomplete": {f"{a}_s{s}": v for (a, s), v in d["incomplete"].items()},
            "runs": {f"{a}_s{s}": {"checks": checks_by_run[(a, s)], **results[(a, s)], "health": health.get((a, s))}
                     for a, s in results},
            "t1": {k: {"accuracy": v["eval_accuracy"], "checks": d["t1_checks"][k]} for k, v in d["t1"].items()},
            "caveats": list(CAVEATS)}
    out.write_text(json.dumps(data, indent=1, default=str) + "\n")
    return data


def main(argv: list[str] | None = None, logs: Path | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--w_condition", action="store_true")
    p.add_argument("--stop_check", nargs=2, metavar=("ARM", "SEED"))
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)
    from analyze_run2b import LOGS, load
    logs = logs or LOGS
    if args.stop_check:            # only the run that just finished: its health decides
        from analyze_onpolicy_sweep import measures
        arm, seed = args.stop_check[0], int(args.stop_check[1])
        run = load(tag(arm, seed), logs)
        rows = [{"run_header": True, **run["header"][0]}] + run["steps"] + run["probe"]
        reason = stop_reason(measures(rows))
        print(f"{tag(arm, seed)}: {'stop the arm: ' + reason if reason else 'go on'}")
        return EXIT_NO if reason else 0
    d = load_everything(logs)
    claim = claims(d["results"], d["stopped"])
    if args.w_condition:
        print(f"arm A: {claim['A_passes']} of {claim['A_seeds']} seeds pass{', stopped' if claim['A_stopped'] else ''};"
              f" arm W {'may run' if claim['W_may_run'] else 'does not run (needs 3 A runs, at least 2 passing, arm not stopped)'}")
        return 0 if claim["W_may_run"] else EXIT_NO
    report(d, args.out or logs / "step3_analysis.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
